"""Sequential data preprocessing for temporal population prediction."""

import polars as pl
import numpy as np
import json
import pickle
from pathlib import Path
from typing import Tuple, List, Dict
from sklearn.preprocessing import StandardScaler, RobustScaler


class SequentialDataPreprocessor:
    def __init__(
        self,
        use_robust_scaler: bool = False,
        apply_scaling: bool = True,
        random_seed: int = 42
    ):
        self.use_robust_scaler = use_robust_scaler
        self.apply_scaling = apply_scaling
        self.random_seed = random_seed

        self.poi_scaler = None
        self.prev_pop_scaler = None
        self.stats = {}

    def fit_transform_poi_features(self, X_poi: np.ndarray) -> np.ndarray:
        if self.apply_scaling:
            self.poi_scaler = RobustScaler() if self.use_robust_scaler else StandardScaler()
            X_poi_scaled = self.poi_scaler.fit_transform(X_poi)
        else:
            X_poi_scaled = X_poi

        return X_poi_scaled

    def transform_poi_features(self, X_poi: np.ndarray) -> np.ndarray:
        if self.apply_scaling:
            return self.poi_scaler.transform(X_poi)
        return X_poi

    def fit_transform_prev_population(self, prev_pop: np.ndarray) -> np.ndarray:
        if self.apply_scaling:
            self.prev_pop_scaler = RobustScaler() if self.use_robust_scaler else StandardScaler()
            prev_pop_scaled = self.prev_pop_scaler.fit_transform(prev_pop.reshape(-1, 1)).flatten()
        else:
            prev_pop_scaled = prev_pop

        return prev_pop_scaled

    def transform_prev_population(self, prev_pop: np.ndarray) -> np.ndarray:
        if self.apply_scaling:
            return self.prev_pop_scaler.transform(prev_pop.reshape(-1, 1)).flatten()
        return prev_pop

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        return y

    def inverse_transform_target(self, y_transformed: np.ndarray) -> np.ndarray:
        return y_transformed


def load_weekly_hourly_data(filepath: str) -> pl.DataFrame:
    print(f"Loading weekly hourly data from {filepath}...")
    df = pl.read_parquet(filepath)
    print(f"  Shape: {df.shape}, hexagons: {df['h3_cell'].n_unique()}")

    if 'avg_weighted_people_count' in df.columns:
        population_col = 'avg_weighted_people_count'
    elif 'avg_population_ratio' in df.columns:
        population_col = 'avg_population_ratio'
    else:
        raise ValueError("No population column found!")

    return df, population_col


def load_poi_data(filepath: str) -> pl.DataFrame:
    print(f"Loading POI data from {filepath}...")
    df = pl.read_csv(filepath)
    poi_columns = [col for col in df.columns if col.startswith('count_') or col == 'total_pois']
    print(f"  Shape: {df.shape}, POI features: {len(poi_columns)}")
    return df


def create_sequential_features(
    weekly_df: pl.DataFrame,
    poi_df: pl.DataFrame,
    population_col: str
) -> pl.DataFrame:
    merged = weekly_df.join(poi_df, on='h3_cell', how='left')
    print(f"  Merged: {len(merged):,} rows")

    if len(merged) == 0:
        raise ValueError("Merge resulted in 0 rows! Check that both files use the same hexagon IDs.")

    poi_columns = [col for col in poi_df.columns if col.startswith('count_') or col == 'total_pois']
    merged = merged.with_columns([pl.col(col).fill_null(0) for col in poi_columns])

    merged = merged.sort(['h3_cell', 'day_of_week', 'hour_of_day'])
    merged = merged.with_columns([pl.col(population_col).alias('current_population')])

    merged = merged.with_columns([
        (2 * np.pi * pl.col('hour_of_day') / 24.0).sin().alias('hour_sin'),
        (2 * np.pi * pl.col('hour_of_day') / 24.0).cos().alias('hour_cos'),
        (2 * np.pi * (pl.col('day_of_week') - 1) / 7.0).sin().alias('day_sin'),
        (2 * np.pi * (pl.col('day_of_week') - 1) / 7.0).cos().alias('day_cos')
    ])

    merged = merged.with_columns([
        pl.col('current_population')
        .shift(1)
        .over(['h3_cell'])
        .alias('prev_hour_population_raw')
    ])

    merged = merged.with_columns([
        ((pl.col('hour_of_day') == 0) & (pl.col('day_of_week') == 1)).alias('is_first_hour')
    ])

    sunday_night = merged.filter(
        (pl.col('day_of_week') == 7) & (pl.col('hour_of_day') == 23)
    ).select(['h3_cell', pl.col('current_population').alias('sunday_23_population')])

    merged = merged.join(sunday_night, on='h3_cell', how='left')

    merged = merged.with_columns([
        pl.when(pl.col('is_first_hour'))
        .then(pl.col('sunday_23_population'))
        .otherwise(pl.col('prev_hour_population_raw'))
        .alias('prev_hour_population')
    ])

    merged = merged.with_columns([
        pl.col('prev_hour_population').fill_null(0.0)
    ])

    merged = merged.drop(['prev_hour_population_raw', 'is_first_hour', 'sunday_23_population'])
    print(f"  Created {len(merged):,} samples ({len(poi_columns)} POI features + temporal + prev_hour)")
    return merged


def split_data_by_hexagon(
    df: pl.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    if len(df) == 0:
        raise ValueError("Cannot split empty dataframe! Check input files.")

    unique_hexagons = df['h3_cell'].unique()
    n_hexagons = len(unique_hexagons)

    if n_hexagons == 0:
        raise ValueError("No hexagons found in dataframe!")

    np.random.seed(random_seed)
    shuffled_hexagons = unique_hexagons.to_numpy()
    np.random.shuffle(shuffled_hexagons)

    train_end = int(n_hexagons * train_ratio)
    val_end = int(n_hexagons * (train_ratio + val_ratio))

    train_hexagons = set(shuffled_hexagons[:train_end])
    val_hexagons = set(shuffled_hexagons[train_end:val_end])
    test_hexagons = set(shuffled_hexagons[val_end:])

    train_df = df.filter(pl.col('h3_cell').is_in(train_hexagons))
    val_df = df.filter(pl.col('h3_cell').is_in(val_hexagons))
    test_df = df.filter(pl.col('h3_cell').is_in(test_hexagons))

    print(f"  Splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,} samples")
    return train_df, val_df, test_df


def save_preprocessed_data(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_columns: List[str],
    preprocessor: SequentialDataPreprocessor,
    output_dir: str
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Saving preprocessed data to: {output_dir}")

    train_df.write_parquet(output_path / 'sequential_train_data.parquet')
    val_df.write_parquet(output_path / 'sequential_val_data.parquet')
    test_df.write_parquet(output_path / 'sequential_test_data.parquet')

    with open(output_path / 'sequential_feature_names.txt', 'w') as f:
        f.write('\n'.join(feature_columns))

    artifacts = {
        'preprocessor': preprocessor,
        'feature_columns': feature_columns
    }

    with open(output_path / 'preprocessing_artifacts.pkl', 'wb') as f:
        pickle.dump(artifacts, f)

    config = {
        'preprocessing_config': {
            'apply_scaling': preprocessor.apply_scaling,
            'use_robust_scaler': preprocessor.use_robust_scaler,
            'random_seed': preprocessor.random_seed
        },
        'data_splits': {
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'test_samples': len(test_df),
            'total_samples': len(train_df) + len(val_df) + len(test_df)
        },
        'features': {
            'total_features': len(feature_columns),
            'feature_list': feature_columns
        }
    }

    with open(output_path / 'sequential_config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print(f"  Features: {len(feature_columns)}, splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")


def main(
    weekly_data_path: str = 'weekly_hourly_hexagon_averages.parquet',
    poi_data_path: str = 'la_hexagon_poi_counts.csv',
    output_dir: str = 'sequential_nn_data',
    use_robust_scaler: bool = False,
    apply_scaling: bool = True,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
):
    weekly_df, population_col = load_weekly_hourly_data(weekly_data_path)
    poi_df = load_poi_data(poi_data_path)

    merged_df = create_sequential_features(weekly_df, poi_df, population_col)

    poi_columns = [col for col in poi_df.columns if col.startswith('count_') or col == 'total_pois']
    temporal_columns = ['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'prev_hour_population']
    feature_columns = poi_columns + temporal_columns

    original_count = merged_df['h3_cell'].n_unique()
    original_rows = len(merged_df)
    feature_sums = merged_df.select(poi_columns).sum_horizontal()
    merged_df = merged_df.with_columns(feature_sums.alias('_feature_sum'))
    merged_df_filtered = merged_df.filter(pl.col('_feature_sum') > 0)
    filtered_hexagons = original_count - merged_df_filtered['h3_cell'].n_unique()
    print(f"  Removed {filtered_hexagons:,} zero-POI hexagons, {merged_df_filtered['h3_cell'].n_unique():,} remaining")
    merged_df = merged_df_filtered.drop('_feature_sum')

    train_df, val_df, test_df = split_data_by_hexagon(
        merged_df, train_ratio, val_ratio, test_ratio, random_seed
    )

    preprocessor = SequentialDataPreprocessor(
        use_robust_scaler=use_robust_scaler,
        apply_scaling=apply_scaling,
        random_seed=random_seed
    )

    X_train_poi = train_df.select(poi_columns).to_numpy()
    X_val_poi = val_df.select(poi_columns).to_numpy()
    X_test_poi = test_df.select(poi_columns).to_numpy()

    X_train_poi_scaled = preprocessor.fit_transform_poi_features(X_train_poi)
    X_val_poi_scaled = preprocessor.transform_poi_features(X_val_poi)
    X_test_poi_scaled = preprocessor.transform_poi_features(X_test_poi)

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

    train_df_final = pl.DataFrame(train_data)
    val_df_final = pl.DataFrame(val_data)
    test_df_final = pl.DataFrame(test_data)

    save_preprocessed_data(
        train_df_final, val_df_final, test_df_final,
        feature_columns, preprocessor, output_dir
    )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Sequential temporal preprocessing pipeline')

    parser.add_argument('--weekly', default='weekly_hourly_hexagon_averages.parquet')
    parser.add_argument('--poi', default='la_hexagon_poi_counts.csv')
    parser.add_argument('--output', default='sequential_nn_data')
    parser.add_argument('--no-scaling', action='store_true')
    parser.add_argument('--robust', action='store_true')
    parser.add_argument('--train', type=float, default=0.7)
    parser.add_argument('--val', type=float, default=0.15)
    parser.add_argument('--test', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    main(
        weekly_data_path=args.weekly,
        poi_data_path=args.poi,
        output_dir=args.output,
        use_robust_scaler=args.robust,
        apply_scaling=not args.no_scaling,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        random_seed=args.seed
    )
