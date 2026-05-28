"""Preprocessing pipeline for multi-output neural network."""

import polars as pl
import numpy as np
import json
import pickle
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer, QuantileTransformer
from sklearn.feature_selection import VarianceThreshold


class DataPreprocessor:
    def __init__(
        self,
        zero_threshold: float = 0.99,
        variance_threshold: float = 0.01,
        use_robust_scaler: bool = False,
        apply_scaling: bool = True,
        target_transform: str = 'none',
        clip_outliers: bool = False,
        outlier_percentile: float = 99.0,
        random_seed: int = 42
    ):
        self.zero_threshold = zero_threshold
        self.variance_threshold = variance_threshold
        self.use_robust_scaler = use_robust_scaler
        self.apply_scaling = apply_scaling
        self.target_transform = target_transform
        self.clip_outliers = clip_outliers
        self.outlier_percentile = outlier_percentile
        self.random_seed = random_seed

        self.feature_scaler = None
        self.variance_selector = None
        self.zero_mask = None
        self.selected_features = None
        self.original_features = None
        self.target_transformer = None
        self.outlier_threshold = None
        self.stats = {}

    def fit_transform_features(
        self,
        X: np.ndarray,
        feature_names: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        self.original_features = feature_names.copy()
        n_original = X.shape[1]

        zero_pct = (X == 0).mean(axis=0)
        self.zero_mask = zero_pct < self.zero_threshold
        X_filtered = X[:, self.zero_mask]
        features_after_zero = [f for f, keep in zip(feature_names, self.zero_mask) if keep]

        n_removed_zero = n_original - X_filtered.shape[1]
        print(f"  Removed {n_removed_zero} zero-dominated features, {X_filtered.shape[1]} remaining")

        X_log = X_filtered

        self.variance_selector = VarianceThreshold(threshold=self.variance_threshold)
        X_var = self.variance_selector.fit_transform(X_log)

        variance_mask = self.variance_selector.get_support()
        features_after_var = [f for f, keep in zip(features_after_zero, variance_mask) if keep]

        n_removed_var = X_log.shape[1] - X_var.shape[1]
        print(f"  Removed {n_removed_var} low-variance features, {X_var.shape[1]} remaining")

        if self.apply_scaling:
            if self.use_robust_scaler:
                self.feature_scaler = RobustScaler()
            else:
                self.feature_scaler = StandardScaler()

            X_scaled = self.feature_scaler.fit_transform(X_var)
        else:
            X_scaled = X_var
            self.feature_scaler = None

        self.selected_features = features_after_var
        self.stats['feature_selection'] = {
            'original_count': n_original,
            'after_zero_filter': len(features_after_zero),
            'after_variance_filter': len(features_after_var),
            'final_count': len(features_after_var),
            'removed_zero': n_removed_zero,
            'removed_variance': n_removed_var,
            'total_removed': n_original - len(features_after_var),
            'removal_percentage': (n_original - len(features_after_var)) / n_original * 100
        }

        print(f"  Features: {n_original} -> {len(features_after_var)} ({self.stats['feature_selection']['removal_percentage']:.1f}% removed)")
        return X_scaled, features_after_var

    def transform_features(self, X: np.ndarray) -> np.ndarray:
        X_filtered = X[:, self.zero_mask]
        X_var = self.variance_selector.transform(X_filtered)

        if self.apply_scaling and self.feature_scaler is not None:
            X_scaled = self.feature_scaler.transform(X_var)
            return X_scaled
        else:
            return X_var

    def transform_targets_total(
        self,
        y_total: np.ndarray,
        fit: bool = False
    ) -> np.ndarray:
        original_shape = y_total.shape
        y_original = y_total.copy()

        if self.clip_outliers:
            if fit:
                self.outlier_threshold = np.percentile(y_total, self.outlier_percentile)
                print(f"\n  Clipping outliers above {self.outlier_percentile}th percentile: {self.outlier_threshold:.2f}")

            if self.outlier_threshold is not None:
                y_total = np.clip(y_total, 0, self.outlier_threshold)

        if self.target_transform == 'none':
            y_transformed = y_total

        elif self.target_transform == 'yeo-johnson':
            if fit:
                self.target_transformer = PowerTransformer(method='yeo-johnson', standardize=False)
                y_flat = y_total.reshape(-1, 1)
                y_transformed_flat = self.target_transformer.fit_transform(y_flat)
                y_transformed = y_transformed_flat.reshape(original_shape)
            else:
                y_flat = y_total.reshape(-1, 1)
                y_transformed_flat = self.target_transformer.transform(y_flat)
                y_transformed = y_transformed_flat.reshape(original_shape)

        elif self.target_transform == 'box-cox':
            epsilon = 1e-6
            y_positive = y_total + epsilon

            if fit:
                self.target_transformer = PowerTransformer(method='box-cox', standardize=False)
                y_flat = y_positive.reshape(-1, 1)
                y_transformed_flat = self.target_transformer.fit_transform(y_flat)
                y_transformed = y_transformed_flat.reshape(original_shape)
            else:
                y_flat = y_positive.reshape(-1, 1)
                y_transformed_flat = self.target_transformer.transform(y_flat)
                y_transformed = y_transformed_flat.reshape(original_shape)

        elif self.target_transform == 'quantile-uniform':
            if fit:
                self.target_transformer = QuantileTransformer(
                    output_distribution='uniform',
                    n_quantiles=min(1000, y_total.size // 10),
                    random_state=self.random_seed
                )
                y_flat = y_total.reshape(-1, 1)
                y_transformed_flat = self.target_transformer.fit_transform(y_flat)
                y_transformed = y_transformed_flat.reshape(original_shape)
            else:
                y_flat = y_total.reshape(-1, 1)
                y_transformed_flat = self.target_transformer.transform(y_flat)
                y_transformed = y_transformed_flat.reshape(original_shape)

        elif self.target_transform == 'quantile-normal':
            if fit:
                self.target_transformer = QuantileTransformer(
                    output_distribution='normal',
                    n_quantiles=min(1000, y_total.size // 10),
                    random_state=self.random_seed
                )
                y_flat = y_total.reshape(-1, 1)
                y_transformed_flat = self.target_transformer.fit_transform(y_flat)
                y_transformed = y_transformed_flat.reshape(original_shape)
            else:
                y_flat = y_total.reshape(-1, 1)
                y_transformed_flat = self.target_transformer.transform(y_flat)
                y_transformed = y_transformed_flat.reshape(original_shape)

        elif self.target_transform == 'robust':
            if fit:
                self.outlier_threshold = np.percentile(y_total, 95)
            y_clipped = np.clip(y_total, 0, self.outlier_threshold)
            y_transformed = y_clipped / (self.outlier_threshold + 1e-8)

        else:
            raise ValueError(f"Unknown target_transform: {self.target_transform}")

        if fit:
            self.stats['target_transform'] = {
                'type': self.target_transform,
                'clip_outliers': self.clip_outliers,
                'outlier_threshold': float(self.outlier_threshold) if self.outlier_threshold is not None else None,
                'original_skewness': float(self._calculate_skewness(y_original)),
                'transformed_skewness': float(self._calculate_skewness(y_transformed)),
                'original_range': [float(y_original.min()), float(y_original.max())],
                'transformed_range': [float(y_transformed.min()), float(y_transformed.max())]
            }

        return y_transformed

    def inverse_transform_targets_total(self, y_transformed: np.ndarray) -> np.ndarray:
        original_shape = y_transformed.shape

        if self.target_transform == 'none':
            return y_transformed

        elif self.target_transform in ['yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal']:
            if self.target_transformer is None:
                raise ValueError("Transformer not fitted.")

            y_flat = y_transformed.reshape(-1, 1)
            y_original_flat = self.target_transformer.inverse_transform(y_flat)

            if self.target_transform == 'box-cox':
                y_original_flat = y_original_flat - 1e-6

            return y_original_flat.reshape(original_shape)

        elif self.target_transform == 'robust':
            if self.outlier_threshold is None:
                raise ValueError("Outlier threshold not set.")
            return y_transformed * self.outlier_threshold

        else:
            raise ValueError(f"Unknown target_transform: {self.target_transform}")

    def _calculate_skewness(self, data: np.ndarray) -> float:
        from scipy import stats
        return float(stats.skew(data.flatten()))



def load_weekly_hourly_data(filepath: str) -> pl.DataFrame:
    print(f"Loading weekly hourly data from {filepath}...")
    df = pl.read_parquet(filepath)
    print(f"  Shape: {df.shape}, hexagons: {df['h3_cell'].n_unique()}")

    has_ratio = 'avg_population_ratio' in df.columns
    has_total = 'avg_weighted_people_count' in df.columns

    if not has_ratio and not has_total:
        raise ValueError("Neither 'avg_population_ratio' nor 'avg_weighted_people_count' found in data!")

    return df


def load_poi_data(filepath: str) -> pl.DataFrame:
    print(f"Loading POI data from {filepath}...")
    df = pl.read_csv(filepath)
    poi_columns = [col for col in df.columns if col.startswith('count_') or col == 'total_pois']
    print(f"  Shape: {df.shape}, hexagons: {df['h3_cell'].n_unique()}, POI features: {len(poi_columns)}")
    return df


def pivot_to_multioutput_format(
    weekly_df: pl.DataFrame,
    poi_df: pl.DataFrame,
    min_population: float = 1.0
) -> Tuple[pl.DataFrame, List[str], List[str]]:
    if 'avg_weighted_people_count' in weekly_df.columns:
        original_count = len(weekly_df)
        weekly_df = weekly_df.filter(pl.col('avg_weighted_people_count') >= min_population)
        filtered_count = original_count - len(weekly_df)
        print(f"  Filtered {filtered_count:,} data points below population threshold {min_population}, {len(weekly_df):,} remaining")
    else:
        print("  Warning: 'avg_weighted_people_count' not found, skipping population filtering")

    # Create day-hour key
    weekly_df = weekly_df.with_columns([
        pl.concat_str([
            pl.lit('day_'),
            pl.col('day_of_week').cast(pl.Utf8),
            pl.lit('_hour_'),
            pl.col('hour_of_day').cast(pl.Utf8)
        ]).alias('day_hour_key')
    ])


    ratio_targets = []
    if 'avg_population_ratio' in weekly_df.columns:
        pivot_ratio = weekly_df.select(['h3_cell', 'day_hour_key', 'avg_population_ratio']).pivot(
            values='avg_population_ratio',
            index='h3_cell',
            on='day_hour_key'
        )
        ratio_targets = [col for col in pivot_ratio.columns if col.startswith('day_')]
        ratio_targets.sort(key=lambda c: tuple(int(x) for x in c.replace('day_', '').replace('_hour_', '_').split('_')))

        # Rename to add _ratio suffix
        ratio_targets_renamed = [f'{col}_ratio' for col in ratio_targets]
        pivot_ratio = pivot_ratio.rename({old: new for old, new in zip(ratio_targets, ratio_targets_renamed)})
        ratio_targets = ratio_targets_renamed
        print(f"  Created {len(ratio_targets)} ratio targets")
    else:
        pivot_ratio = None

    total_targets = []
    if 'avg_weighted_people_count' in weekly_df.columns:
        pivot_total = weekly_df.select(['h3_cell', 'day_hour_key', 'avg_weighted_people_count']).pivot(
            values='avg_weighted_people_count',
            index='h3_cell',
            on='day_hour_key'
        )
        total_targets = [col for col in pivot_total.columns if col.startswith('day_')]
        total_targets.sort(key=lambda c: tuple(int(x) for x in c.replace('day_', '').replace('_hour_', '_').split('_')))

        # Rename to add _total suffix
        total_targets_renamed = [f'{col}_total' for col in total_targets]
        pivot_total = pivot_total.rename({old: new for old, new in zip(total_targets, total_targets_renamed)})
        total_targets = total_targets_renamed
        print(f"  Created {len(total_targets)} total population targets")
    else:
        pivot_total = None

    if pivot_ratio is not None and pivot_total is not None:
        merged = pivot_ratio.join(pivot_total, on='h3_cell', how='outer')
    elif pivot_ratio is not None:
        merged = pivot_ratio
    elif pivot_total is not None:
        merged = pivot_total
    else:
        raise ValueError("No targets available to pivot!")

    merged = merged.join(poi_df, on='h3_cell', how='left')

    poi_columns = [col for col in poi_df.columns if col.startswith('count_') or col == 'total_pois']
    merged = merged.with_columns([pl.col(col).fill_null(0) for col in poi_columns])

    all_targets = ratio_targets + total_targets
    merged = merged.with_columns([pl.col(col).fill_null(0.0) for col in all_targets])

    print(f"  Merged: {merged.height} hexagons, {len(poi_columns)} POI features, {len(all_targets)} targets")
    return merged, ratio_targets, total_targets


def split_data_by_hexagon(
    df: pl.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    print(f"Splitting: train={train_ratio:.0%}, val={val_ratio:.0%}, test={test_ratio:.0%}")

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    np.random.seed(random_seed)
    df = df.with_columns([
        pl.Series('_random', np.random.random(len(df)))
    ])

    train_df = df.filter(pl.col('_random') < train_ratio)
    val_df = df.filter((pl.col('_random') >= train_ratio) & (pl.col('_random') < train_ratio + val_ratio))
    test_df = df.filter(pl.col('_random') >= train_ratio + val_ratio)

    train_df = train_df.drop('_random')
    val_df = val_df.drop('_random')
    test_df = test_df.drop('_random')

    print(f"  Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,}")
    return train_df, val_df, test_df


def save_preprocessed_data(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_columns: List[str],
    ratio_targets: List[str],
    total_targets: List[str],
    preprocessor: DataPreprocessor,
    output_dir: str
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Saving preprocessed data to: {output_dir}")

    train_df.write_parquet(output_path / 'multioutput_train_data.parquet')
    val_df.write_parquet(output_path / 'multioutput_val_data.parquet')
    test_df.write_parquet(output_path / 'multioutput_test_data.parquet')

    with open(output_path / 'multioutput_feature_names.txt', 'w') as f:
        f.write('\n'.join(feature_columns))

    if ratio_targets:
        with open(output_path / 'multioutput_target_names_ratio.txt', 'w') as f:
            f.write('\n'.join(ratio_targets))

    if total_targets:
        with open(output_path / 'multioutput_target_names_total.txt', 'w') as f:
            f.write('\n'.join(total_targets))

    all_targets = ratio_targets + total_targets
    if all_targets:
        with open(output_path / 'multioutput_target_names.txt', 'w') as f:
            f.write('\n'.join(all_targets))

    artifacts = {
        'preprocessor': preprocessor,
        'feature_columns': feature_columns,
        'ratio_targets': ratio_targets,
        'total_targets': total_targets
    }

    with open(output_path / 'preprocessing_artifacts.pkl', 'wb') as f:
        pickle.dump(artifacts, f)

    config = {
        'preprocessing_config': {
            'zero_threshold': preprocessor.zero_threshold,
            'variance_threshold': preprocessor.variance_threshold,
            'scaler_type': 'RobustScaler' if preprocessor.use_robust_scaler else 'StandardScaler',
            'random_seed': preprocessor.random_seed
        },
        'data_splits': {
            'train_hexagons': len(train_df),
            'val_hexagons': len(val_df),
            'test_hexagons': len(test_df),
            'total_hexagons': len(train_df) + len(val_df) + len(test_df)
        },
        'features': {
            'original_count': len(preprocessor.original_features),
            'final_count': len(feature_columns),
            'removed_count': len(preprocessor.original_features) - len(feature_columns),
            'removal_percentage': (len(preprocessor.original_features) - len(feature_columns)) / len(preprocessor.original_features) * 100
        },
        'targets': {
            'ratio_count': len(ratio_targets),
            'total_count': len(total_targets),
            'total_outputs': len(ratio_targets) + len(total_targets)
        },
        'feature_selection_stats': preprocessor.stats.get('feature_selection', {})
    }

    with open(output_path / 'preprocessing_config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print(f"  Features: {len(preprocessor.original_features)} -> {len(feature_columns)} ({config['features']['removal_percentage']:.1f}% removed)")
    print(f"  Targets: {len(ratio_targets)} ratio + {len(total_targets)} total")
    print(f"  Splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")


def main(
    weekly_data_path: str = 'weekly_hourly_hexagon_averages.parquet',
    poi_data_path: str = 'la_hexagon_poi_counts.csv',
    output_dir: str = 'multioutput_nn_data_preprocessed',
    zero_threshold: float = 0.99,
    variance_threshold: float = 0.01,
    use_robust_scaler: bool = False,
    apply_scaling: bool = True,
    target_transform: str = 'none',
    clip_outliers: bool = True,
    outlier_percentile: float = 99.0,
    min_population: float = 1.0,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
):
    """Preprocessing pipeline for multi-output neural network.
    """
    print(f"Config: zero_thresh={zero_threshold}, var_thresh={variance_threshold}, target_transform={target_transform}")
    weekly_df = load_weekly_hourly_data(weekly_data_path)
    poi_df = load_poi_data(poi_data_path)

    # Pivot to multi-output format (with population filtering)
    merged_df, ratio_targets, total_targets = pivot_to_multioutput_format(
        weekly_df, poi_df, min_population=min_population
    )

    poi_columns = [col for col in merged_df.columns if col.startswith('count_') or col == 'total_pois']
    road_columns = [col for col in merged_df.columns if col.startswith('road_')]
    feature_columns = poi_columns + road_columns

    print(f"Features: {len(poi_columns)} POI + {len(road_columns)} road = {len(feature_columns)} total")

    original_count = len(merged_df)
    feature_sums = merged_df.select(feature_columns).sum_horizontal()
    merged_df = merged_df.with_columns(feature_sums.alias('_feature_sum'))
    merged_df_filtered = merged_df.filter(pl.col('_feature_sum') > 0)
    filtered_count = original_count - len(merged_df_filtered)
    print(f"  Removed {filtered_count:,} all-zero hexagons, {len(merged_df_filtered):,} remaining")
    merged_df = merged_df_filtered.drop('_feature_sum')

    train_df, val_df, test_df = split_data_by_hexagon(
        merged_df, train_ratio, val_ratio, test_ratio, random_seed
    )

    preprocessor = DataPreprocessor(
        zero_threshold=zero_threshold,
        variance_threshold=variance_threshold,
        use_robust_scaler=use_robust_scaler,
        apply_scaling=apply_scaling,
        target_transform=target_transform,
        clip_outliers=clip_outliers,
        outlier_percentile=outlier_percentile,
        random_seed=random_seed
    )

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
        for i, target in enumerate(ratio_targets):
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


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Preprocessing pipeline for multi-output neural network')

    parser.add_argument('--weekly', default='weekly_hourly_hexagon_averages.parquet',
                        help='Path to weekly hourly averages parquet file')
    parser.add_argument('--poi', default='la_hexagon_poi_counts.csv',
                        help='Path to POI counts CSV file')
    parser.add_argument('--output', default='multioutput_nn_data_preprocessed',
                        help='Output directory for preprocessed data')
    parser.add_argument('--zero-thresh', type=float, default=0.99,
                        help='Remove features with >X zeros (default: 0.99 = 99%%)')
    parser.add_argument('--var-thresh', type=float, default=0.01,
                        help='Minimum variance threshold (default: 0.01)')
    parser.add_argument('--robust', action='store_true',
                        help='Use RobustScaler instead of StandardScaler')
    parser.add_argument('--no-scaling', action='store_true',
                        help='Disable StandardScaler/RobustScaler')
    parser.add_argument('--target-transform', type=str, default='none',
                        choices=['yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal', 'robust', 'none'],
                        help='Target transformation method (default: none)')
    parser.add_argument('--clip-outliers', action='store_true',
                        help='Clip outliers before transformation')
    parser.add_argument('--outlier-percentile', type=float, default=99.0,
                        help='Percentile threshold for outlier clipping (default: 99.0)')
    parser.add_argument('--min-population', type=float, default=1.0,
                        help='Minimum total population threshold - remove data points below this (default: 1.0)')
    parser.add_argument('--train', type=float, default=0.7,
                        help='Training set ratio (default: 0.7)')
    parser.add_argument('--val', type=float, default=0.15,
                        help='Validation set ratio (default: 0.15)')
    parser.add_argument('--test', type=float, default=0.15,
                        help='Test set ratio (default: 0.15)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    args = parser.parse_args()

    main(
        weekly_data_path=args.weekly,
        poi_data_path=args.poi,
        output_dir=args.output,
        zero_threshold=args.zero_thresh,
        variance_threshold=args.var_thresh,
        use_robust_scaler=args.robust,
        apply_scaling=not args.no_scaling,
        target_transform=args.target_transform,
        clip_outliers=args.clip_outliers,
        outlier_percentile=args.outlier_percentile,
        min_population=args.min_population,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        random_seed=args.seed
    )
