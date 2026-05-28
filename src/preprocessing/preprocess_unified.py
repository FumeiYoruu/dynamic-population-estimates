"""Unified preprocessing pipeline generating both multi-output and sequential datasets."""

import polars as pl
import numpy as np
import json
import pickle
from pathlib import Path
from typing import Tuple, List, Dict, Set
from sklearn.preprocessing import StandardScaler, RobustScaler

from src.preprocessing.preprocess_multioutput_data import DataPreprocessor
from src.preprocessing.preprocess_sequential_data import SequentialDataPreprocessor


def load_and_filter_data(
    weekly_data_path: str,
    poi_data_path: str,
    min_population: float = 1.0
) -> Tuple[pl.DataFrame, pl.DataFrame, str, List[str]]:
    print(f"Loading weekly data from {weekly_data_path}...")
    weekly_df = pl.read_parquet(weekly_data_path)
    print(f"  Shape: {weekly_df.shape}, hexagons: {weekly_df['h3_cell'].n_unique()}")

    if 'avg_weighted_people_count' in weekly_df.columns:
        population_col = 'avg_weighted_people_count'
    elif 'avg_population_ratio' in weekly_df.columns:
        population_col = 'avg_population_ratio'
    else:
        raise ValueError("No population column found!")

    print(f"Loading POI data from {poi_data_path}...")
    poi_df = pl.read_csv(poi_data_path)
    poi_columns = [col for col in poi_df.columns if col.startswith('count_') or col == 'total_pois']
    road_columns = [col for col in poi_df.columns if col.startswith('road_')]
    print(f"  Shape: {poi_df.shape}, POI features: {len(poi_columns)}, road features: {len(road_columns)}")

    original_count = len(weekly_df)
    if population_col in weekly_df.columns and min_population > 0:
        weekly_df = weekly_df.filter(pl.col(population_col) >= min_population)
        filtered_count = original_count - len(weekly_df)
        print(f"  Filtered {filtered_count:,} low-population rows, {len(weekly_df):,} remaining")

    merged = weekly_df.join(poi_df, on='h3_cell', how='left')
    all_feature_cols = poi_columns + road_columns
    merged = merged.with_columns([pl.col(col).fill_null(0) for col in all_feature_cols])

    merged = merged.with_columns([
        pl.sum_horizontal([pl.col(c) for c in poi_columns]).alias('_poi_sum_row')
    ])
    hexagon_feature_sums = merged.group_by('h3_cell').agg([
        pl.col('_poi_sum_row').max().alias('_poi_sum')
    ])
    valid_hexagons = hexagon_feature_sums.filter(pl.col('_poi_sum') > 0)['h3_cell']

    original_hexagons = merged['h3_cell'].n_unique()
    filtered_weekly_df = weekly_df.filter(pl.col('h3_cell').is_in(valid_hexagons))
    remaining_hexagons = filtered_weekly_df['h3_cell'].n_unique()
    print(f"  Removed {original_hexagons - remaining_hexagons:,} zero-POI hexagons, {remaining_hexagons:,} remaining")

    poi_df = poi_df.filter(pl.col('h3_cell').is_in(valid_hexagons))
    return filtered_weekly_df, poi_df, population_col, poi_columns


def split_hexagons_once(
    weekly_df: pl.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[Set[str], Set[str], Set[str]]:
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    unique_hexagons = weekly_df['h3_cell'].unique().to_numpy()
    n_hexagons = len(unique_hexagons)

    np.random.seed(random_seed)
    np.random.shuffle(unique_hexagons)

    train_end = int(n_hexagons * train_ratio)
    val_end = int(n_hexagons * (train_ratio + val_ratio))

    train_hexagons = set(unique_hexagons[:train_end])
    val_hexagons = set(unique_hexagons[train_end:val_end])
    test_hexagons = set(unique_hexagons[val_end:])

    print(f"Hexagon splits: train={len(train_hexagons):,}, val={len(val_hexagons):,}, test={len(test_hexagons):,}")
    return train_hexagons, val_hexagons, test_hexagons


def generate_multioutput_format(
    weekly_df: pl.DataFrame,
    poi_df: pl.DataFrame,
    population_col: str,
    train_hexagons: Set[str],
    val_hexagons: Set[str],
    test_hexagons: Set[str],
    output_dir: str,
    preprocessor_config: Dict
):
    print(f"Generating multi-output format -> {output_dir}")
    from src.preprocessing.preprocess_multioutput_data import (
        pivot_to_multioutput_format,
        save_preprocessed_data
    )

    merged_df, ratio_targets, total_targets = pivot_to_multioutput_format(
        weekly_df, poi_df, min_population=0.0
    )

    poi_columns = [col for col in merged_df.columns if col.startswith('count_') or col == 'total_pois']
    road_columns = [col for col in merged_df.columns if col.startswith('road_')]
    feature_columns = poi_columns + road_columns

    train_df = merged_df.filter(pl.col('h3_cell').is_in(train_hexagons))
    val_df = merged_df.filter(pl.col('h3_cell').is_in(val_hexagons))
    test_df = merged_df.filter(pl.col('h3_cell').is_in(test_hexagons))

    print(f"  Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,} hexagons")

    preprocessor = DataPreprocessor(**preprocessor_config)

    X_train = train_df.select(feature_columns).to_numpy()
    X_val = val_df.select(feature_columns).to_numpy()
    X_test = test_df.select(feature_columns).to_numpy()

    X_train_scaled, selected_features = preprocessor.fit_transform_features(X_train, feature_columns)
    X_val_scaled = preprocessor.transform_features(X_val)
    X_test_scaled = preprocessor.transform_features(X_test)

    if total_targets:
        y_train_total = train_df.select(total_targets).to_numpy()
        y_val_total = val_df.select(total_targets).to_numpy()
        y_test_total = test_df.select(total_targets).to_numpy()

        y_train_total_transformed = preprocessor.transform_targets_total(y_train_total, fit=True)
        y_val_total_transformed = preprocessor.transform_targets_total(y_val_total, fit=False)
        y_test_total_transformed = preprocessor.transform_targets_total(y_test_total, fit=False)

    train_data = {'h3_cell': train_df['h3_cell'].to_list()}
    val_data = {'h3_cell': val_df['h3_cell'].to_list()}
    test_data = {'h3_cell': test_df['h3_cell'].to_list()}

    for i, feat in enumerate(selected_features):
        train_data[feat] = X_train_scaled[:, i]
        val_data[feat] = X_val_scaled[:, i]
        test_data[feat] = X_test_scaled[:, i]

    if ratio_targets:
        for target in ratio_targets:
            train_data[target] = train_df[target].to_list()
            val_data[target] = val_df[target].to_list()
            test_data[target] = test_df[target].to_list()

    if total_targets:
        for i, target in enumerate(total_targets):
            train_data[target] = y_train_total_transformed[:, i]
            val_data[target] = y_val_total_transformed[:, i]
            test_data[target] = y_test_total_transformed[:, i]

    train_df_final = pl.DataFrame(train_data)
    val_df_final = pl.DataFrame(val_data)
    test_df_final = pl.DataFrame(test_data)

    save_preprocessed_data(
        train_df_final, val_df_final, test_df_final,
        selected_features, ratio_targets, total_targets,
        preprocessor, output_dir
    )


def generate_sequential_format(
    weekly_df: pl.DataFrame,
    poi_df: pl.DataFrame,
    population_col: str,
    train_hexagons: Set[str],
    val_hexagons: Set[str],
    test_hexagons: Set[str],
    output_dir: str,
    preprocessor_config: Dict
):
    print(f"Generating sequential format -> {output_dir}")
    from src.preprocessing.preprocess_sequential_data import (
        create_sequential_features,
        save_preprocessed_data
    )

    merged_df = create_sequential_features(weekly_df, poi_df, population_col)

    poi_columns = [col for col in poi_df.columns if col.startswith('count_') or col == 'total_pois']
    road_columns = [col for col in poi_df.columns if col.startswith('road_')]
    temporal_columns = ['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'prev_hour_population']
    feature_columns = poi_columns + road_columns + temporal_columns

    train_df = merged_df.filter(pl.col('h3_cell').is_in(train_hexagons))
    val_df = merged_df.filter(pl.col('h3_cell').is_in(val_hexagons))
    test_df = merged_df.filter(pl.col('h3_cell').is_in(test_hexagons))

    print(f"  Train: {len(train_hexagons):,} hexagons, {len(train_df):,} samples")
    print(f"  Val: {len(val_hexagons):,} hexagons, {len(val_df):,} samples")
    print(f"  Test: {len(test_hexagons):,} hexagons, {len(test_df):,} samples")

    preprocessor = SequentialDataPreprocessor(**preprocessor_config)

    X_train_poi = train_df.select(poi_columns).to_numpy()
    X_val_poi = val_df.select(poi_columns).to_numpy()
    X_test_poi = test_df.select(poi_columns).to_numpy()

    X_train_poi_scaled = preprocessor.fit_transform_poi_features(X_train_poi)
    X_val_poi_scaled = preprocessor.transform_poi_features(X_val_poi)
    X_test_poi_scaled = preprocessor.transform_poi_features(X_test_poi)

    if road_columns:
        X_train_road = train_df.select(road_columns).to_numpy()
        X_val_road = val_df.select(road_columns).to_numpy()
        X_test_road = test_df.select(road_columns).to_numpy()

        X_train_road_scaled = preprocessor.fit_transform_poi_features(X_train_road)
        X_val_road_scaled = preprocessor.transform_poi_features(X_val_road)
        X_test_road_scaled = preprocessor.transform_poi_features(X_test_road)

    prev_train = train_df['prev_hour_population'].to_numpy()
    prev_val = val_df['prev_hour_population'].to_numpy()
    prev_test = test_df['prev_hour_population'].to_numpy()

    prev_train_scaled = preprocessor.fit_transform_prev_population(prev_train)
    prev_val_scaled = preprocessor.transform_prev_population(prev_val)
    prev_test_scaled = preprocessor.transform_prev_population(prev_test)

    hour_sin_train = train_df['hour_sin'].to_numpy()
    hour_cos_train = train_df['hour_cos'].to_numpy()
    day_sin_train = train_df['day_sin'].to_numpy()
    day_cos_train = train_df['day_cos'].to_numpy()

    hour_sin_val = val_df['hour_sin'].to_numpy()
    hour_cos_val = val_df['hour_cos'].to_numpy()
    day_sin_val = val_df['day_sin'].to_numpy()
    day_cos_val = val_df['day_cos'].to_numpy()

    hour_sin_test = test_df['hour_sin'].to_numpy()
    hour_cos_test = test_df['hour_cos'].to_numpy()
    day_sin_test = test_df['day_sin'].to_numpy()
    day_cos_test = test_df['day_cos'].to_numpy()

    y_train = train_df['current_population'].to_numpy()
    y_val = val_df['current_population'].to_numpy()
    y_test = test_df['current_population'].to_numpy()

    y_train_transformed = preprocessor.transform_target(y_train)
    y_val_transformed = preprocessor.transform_target(y_val)
    y_test_transformed = preprocessor.transform_target(y_test)

    train_data = {
        'h3_cell': train_df['h3_cell'],
        'hour_sin': hour_sin_train,
        'hour_cos': hour_cos_train,
        'day_sin': day_sin_train,
        'day_cos': day_cos_train,
        'prev_hour_population': prev_train_scaled,
        'current_population': y_train_transformed
    }

    val_data = {
        'h3_cell': val_df['h3_cell'],
        'hour_sin': hour_sin_val,
        'hour_cos': hour_cos_val,
        'day_sin': day_sin_val,
        'day_cos': day_cos_val,
        'prev_hour_population': prev_val_scaled,
        'current_population': y_val_transformed
    }

    test_data = {
        'h3_cell': test_df['h3_cell'],
        'hour_sin': hour_sin_test,
        'hour_cos': hour_cos_test,
        'day_sin': day_sin_test,
        'day_cos': day_cos_test,
        'prev_hour_population': prev_test_scaled,
        'current_population': y_test_transformed
    }

    poi_train_dict = {feat: X_train_poi_scaled[:, i] for i, feat in enumerate(poi_columns)}
    poi_val_dict = {feat: X_val_poi_scaled[:, i] for i, feat in enumerate(poi_columns)}
    poi_test_dict = {feat: X_test_poi_scaled[:, i] for i, feat in enumerate(poi_columns)}

    train_data.update(poi_train_dict)
    val_data.update(poi_val_dict)
    test_data.update(poi_test_dict)

    if road_columns:
        road_train_dict = {feat: X_train_road_scaled[:, i] for i, feat in enumerate(road_columns)}
        road_val_dict = {feat: X_val_road_scaled[:, i] for i, feat in enumerate(road_columns)}
        road_test_dict = {feat: X_test_road_scaled[:, i] for i, feat in enumerate(road_columns)}

        train_data.update(road_train_dict)
        val_data.update(road_val_dict)
        test_data.update(road_test_dict)

    train_df_final = pl.DataFrame(train_data)
    val_df_final = pl.DataFrame(val_data)
    test_df_final = pl.DataFrame(test_data)

    save_preprocessed_data(
        train_df_final, val_df_final, test_df_final,
        feature_columns, preprocessor, output_dir
    )


def main(
    weekly_data_path: str = 'weekly_hourly_hexagon_averages.parquet',
    poi_data_path: str = 'la_hexagon_poi_counts.csv',
    output_base: str = 'unified_data',
    min_population: float = 1.0,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    use_robust_scaler_multioutput: bool = False,
    apply_scaling_multioutput: bool = True,
    target_transform: str = 'none',
    use_robust_scaler_sequential: bool = False,
    apply_scaling_sequential: bool = True
):
    print(f"Unified preprocessing: {weekly_data_path} -> {output_base}")
    filtered_weekly_df, poi_df, population_col, poi_columns = load_and_filter_data(
        weekly_data_path, poi_data_path, min_population
    )

    train_hexagons, val_hexagons, test_hexagons = split_hexagons_once(
        filtered_weekly_df, train_ratio, val_ratio, test_ratio, random_seed
    )

    split_metadata = {
        'train_hexagons': sorted(list(train_hexagons)),
        'val_hexagons': sorted(list(val_hexagons)),
        'test_hexagons': sorted(list(test_hexagons)),
        'random_seed': random_seed,
        'train_count': len(train_hexagons),
        'val_count': len(val_hexagons),
        'test_count': len(test_hexagons)
    }

    split_path = Path(f"{output_base}_splits.json")
    with open(split_path, 'w') as f:
        json.dump(split_metadata, f, indent=2)
    print(f"Saved hexagon splits to {split_path}")

    multioutput_dir = f"{output_base}_multioutput"
    multioutput_config = {
        'zero_threshold': 0.99,
        'variance_threshold': 0.01,
        'use_robust_scaler': use_robust_scaler_multioutput,
        'apply_scaling': apply_scaling_multioutput,
        'target_transform': target_transform,
        'random_seed': random_seed
    }

    generate_multioutput_format(
        filtered_weekly_df, poi_df, population_col,
        train_hexagons, val_hexagons, test_hexagons,
        multioutput_dir, multioutput_config
    )

    sequential_dir = f"{output_base}_sequential"
    sequential_config = {
        'use_robust_scaler': use_robust_scaler_sequential,
        'apply_scaling': apply_scaling_sequential,
        'random_seed': random_seed
    }

    generate_sequential_format(
        filtered_weekly_df, poi_df, population_col,
        train_hexagons, val_hexagons, test_hexagons,
        sequential_dir, sequential_config
    )

    print(f"Done. Outputs: {multioutput_dir}/, {sequential_dir}/, {split_path}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Unified preprocessing for both multi-output and sequential models')

    parser.add_argument('--weekly', default='weekly_hourly_hexagon_averages.parquet',
                        help='Path to weekly hourly averages parquet file')
    parser.add_argument('--poi', default='la_hexagon_poi_counts.csv',
                        help='Path to POI counts CSV file')
    parser.add_argument('--output_base', default='unified_data',
                        help='Base name for output directories')
    parser.add_argument('--min_population', type=float, default=1.0,
                        help='Minimum population threshold (default: 1.0)')
    parser.add_argument('--train', type=float, default=0.7,
                        help='Training set ratio (default: 0.7)')
    parser.add_argument('--val', type=float, default=0.15,
                        help='Validation set ratio (default: 0.15)')
    parser.add_argument('--test', type=float, default=0.15,
                        help='Test set ratio (default: 0.15)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    parser.add_argument('--robust_multioutput', action='store_true')
    parser.add_argument('--no_scaling_multioutput', action='store_true')
    parser.add_argument('--target_transform', type=str, default='none',
                        choices=['yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal', 'robust', 'none'])
    parser.add_argument('--robust_sequential', action='store_true')
    parser.add_argument('--no_scaling_sequential', action='store_true')

    args = parser.parse_args()

    main(
        weekly_data_path=args.weekly,
        poi_data_path=args.poi,
        output_base=args.output_base,
        min_population=args.min_population,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        random_seed=args.seed,
        use_robust_scaler_multioutput=args.robust_multioutput,
        apply_scaling_multioutput=not args.no_scaling_multioutput,
        target_transform=args.target_transform,
        use_robust_scaler_sequential=args.robust_sequential,
        apply_scaling_sequential=not args.no_scaling_sequential
    )
