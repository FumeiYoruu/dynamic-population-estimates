"""
Road Feature Preprocessing Pipeline
"""

import polars as pl
import numpy as np
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from sklearn.preprocessing import RobustScaler, StandardScaler


# Road hierarchy weights for weighted accessibility score
ROAD_HIERARCHY_WEIGHTS = {
    'motorway':       6.0,
    'trunk':          5.5,
    'primary':        5.0,
    'secondary':      4.0,
    'tertiary':       3.0,
    'residential':    2.5,
    'motorway_link':  4.0,
    'trunk_link':     3.5,
    'primary_link':   3.0,
    'secondary_link': 2.5,
    'tertiary_link':  2.0,
    'service':        1.5,
    'unclassified':   1.5,
    'living_street':  1.5,
    'pedestrian':     1.0,
    'track':          0.5,
    'footway':        0.5,
    'cycleway':       0.5,
    'path':           0.5,
}

MAJOR_ROAD_TYPES = ['motorway', 'trunk', 'primary', 'secondary', 'tertiary',
                    'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link']

MINOR_ROAD_TYPES = ['residential', 'service', 'unclassified', 'living_street',
                    'pedestrian', 'track', 'footway', 'cycleway', 'path']


class RoadFeatureProcessor:
    """
    Preprocessor for road network features with road-specific transformations.
    """

    def __init__(
        self,
        zero_threshold: float = 0.95,
        add_derived_features: bool = True,
        drop_type_counts: bool = False,
        drop_redundant_lengths: bool = False,
        apply_scale: bool = False,
        use_robust_scaler: bool = True,
    ):
        self.zero_threshold = zero_threshold
        self.add_derived_features = add_derived_features
        self.drop_type_counts = drop_type_counts
        self.drop_redundant_lengths = drop_redundant_lengths
        self.apply_scale = apply_scale
        self.use_robust_scaler = use_robust_scaler

        # Fitted state (populated during fit_transform)
        self.scaler: Optional[RobustScaler | StandardScaler] = None
        self.kept_columns: Optional[List[str]] = None  # After zero filter
        self.output_columns: Optional[List[str]] = None  # Final column names
        self.zero_mask: Optional[np.ndarray] = None
        self.stats: Dict = {}

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        print("\n" + "="*80)
        print("ROAD FEATURE PREPROCESSING PIPELINE")
        print("="*80)

        road_cols = [c for c in df.columns if c.startswith('road_')]
        print(f"\nInput: {len(df)} hexagons, {len(road_cols)} road feature columns")
        print(f"  Length columns: {len([c for c in road_cols if 'length' in c])}")
        print(f"  Count columns:  {len([c for c in road_cols if 'count' in c])}")
        print(f"  Other columns:  {len([c for c in road_cols if 'length' not in c and 'count' not in c])}")

        df, road_cols = self._step_drop_sparse(df, road_cols)
        if self.drop_type_counts:
            df, road_cols = self._step_drop_type_counts(df, road_cols)
        if self.add_derived_features:
            df, road_cols = self._step_add_derived_features(df, road_cols)
        if self.drop_redundant_lengths and self.add_derived_features:
            df, road_cols = self._step_drop_redundant_lengths(df, road_cols)
        if self.apply_scale:
            df, road_cols = self._step_apply_scale(df, road_cols, fit=True)

        self.output_columns = road_cols

        return df

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        if self.output_columns is None:
            raise ValueError("Call fit_transform first.")

        road_cols = [c for c in df.columns if c.startswith('road_')]

        if self.drop_type_counts:
            df, road_cols = self._step_drop_type_counts(df, road_cols)

        if self.add_derived_features:
            df, road_cols = self._step_add_derived_features(df, road_cols)

        if self.drop_redundant_lengths and self.add_derived_features:
            df, road_cols = self._step_drop_redundant_lengths(df, road_cols)

        if self.apply_scale and self.scaler is not None:
            df, road_cols = self._step_apply_scale(df, road_cols, fit=False)

        return df


    def _step_drop_sparse(
        self, df: pl.DataFrame, road_cols: List[str]
    ) -> Tuple[pl.DataFrame, List[str]]:
        print(f"\nRemoving road type columns with >{self.zero_threshold*100:.0f}% zeros...")

        # Only filter per-type columns, never drop aggregate columns
        aggregate_cols = {'road_density_km_per_sq_km', 'total_road_length_km', 'road_count'}
        type_cols = [c for c in road_cols if c not in aggregate_cols]

        X = df.select(type_cols).to_numpy()
        zero_pct = (X == 0).mean(axis=0)
        keep_mask = zero_pct < self.zero_threshold

        dropped = [c for c, keep in zip(type_cols, keep_mask) if not keep]
        kept_type_cols = [c for c, keep in zip(type_cols, keep_mask) if keep]

        if dropped:
            df = df.drop(dropped)
            print(f"  Dropped {len(dropped)} sparse columns: {dropped}")
        else:
            print(f"  No columns dropped (all below threshold)")

        remaining = [c for c in aggregate_cols if c in df.columns] + kept_type_cols
        self.stats['sparse_columns_dropped'] = len(dropped)
        print(f"  Remaining: {len(remaining)} road columns")

        return df, remaining

    def _step_drop_type_counts(
        self, df: pl.DataFrame, road_cols: List[str]
    ) -> Tuple[pl.DataFrame, List[str]]:
        print(f"\n Dropping per-type road count columns...")

        # Keep road_count (total) but drop road_count_<type>
        count_type_cols = [c for c in road_cols
                           if c.startswith('road_count_')]
        if count_type_cols:
            df = df.drop(count_type_cols)
            road_cols = [c for c in road_cols if c not in count_type_cols]
            print(f"  Dropped {len(count_type_cols)} per-type count columns")
        else:
            print(f"  No per-type count columns found")

        self.stats['type_count_columns_dropped'] = len(count_type_cols)
        return df, road_cols

    def _step_add_derived_features(
        self, df: pl.DataFrame, road_cols: List[str]
    ) -> Tuple[pl.DataFrame, List[str]]:
        print(f"\nAdding derived road features...")
        new_cols = []

        total_length_col = 'total_road_length_km'
        total_count_col = 'road_count'
        epsilon = 1e-8  # Avoid division by zero

        has_total_length = total_length_col in df.columns
        has_total_count = total_count_col in df.columns

        # --- Major road ratio ---
        major_length_cols = [f'road_length_{t}_km' for t in MAJOR_ROAD_TYPES
                             if f'road_length_{t}_km' in df.columns]
        if major_length_cols and has_total_length:
            major_sum = df.select(major_length_cols).sum_horizontal()
            df = df.with_columns([
                (major_sum / (pl.col(total_length_col) + epsilon))
                .alias('road_major_ratio')
            ])
            new_cols.append('road_major_ratio')
            print(f"  + road_major_ratio  (major road fraction of total length)")

        # --- Minor road ratio ---
        minor_length_cols = [f'road_length_{t}_km' for t in MINOR_ROAD_TYPES
                             if f'road_length_{t}_km' in df.columns]
        if minor_length_cols and has_total_length:
            minor_sum = df.select(minor_length_cols).sum_horizontal()
            df = df.with_columns([
                (minor_sum / (pl.col(total_length_col) + epsilon))
                .alias('road_minor_ratio')
            ])
            new_cols.append('road_minor_ratio')
            print(f"  + road_minor_ratio  (minor road fraction of total length)")

        # --- Intersection density ---
        if has_total_count and has_total_length:
            df = df.with_columns([
                (pl.col(total_count_col) / (pl.col(total_length_col) + epsilon))
                .alias('road_intersection_density')
            ])
            new_cols.append('road_intersection_density')
            print(f"  + road_intersection_density  (segments per km = fragmentation)")

        # --- Weighted accessibility score ---
        weighted_terms = []
        for rtype, weight in ROAD_HIERARCHY_WEIGHTS.items():
            col = f'road_length_{rtype}_km'
            if col in df.columns:
                weighted_terms.append(pl.col(col) * weight)

        if weighted_terms:
            weighted_sum = weighted_terms[0]
            for term in weighted_terms[1:]:
                weighted_sum = weighted_sum + term
            df = df.with_columns([weighted_sum.alias('road_weighted_accessibility')])
            new_cols.append('road_weighted_accessibility')
            print(f"  + road_weighted_accessibility  (hierarchy-weighted total length)")

        # --- Road type entropy ---
        all_length_cols = [f'road_length_{t}_km' for t in ROAD_HIERARCHY_WEIGHTS
                           if f'road_length_{t}_km' in df.columns]
        if len(all_length_cols) >= 2 and has_total_length:
            entropy_expr = self._build_entropy_expression(all_length_cols, total_length_col)
            df = df.with_columns([entropy_expr.alias('road_type_entropy')])
            new_cols.append('road_type_entropy')
            print(f"  + road_type_entropy  (Shannon entropy of type distribution)")

        road_cols = road_cols + new_cols
        self.stats['derived_features_added'] = len(new_cols)
        print(f"  Added {len(new_cols)} derived features")

        return df, road_cols

    def _build_entropy_expression(
        self, length_cols: List[str], total_col: str
    ) -> pl.Expr:
        
        epsilon = 1e-8
        entropy_terms = []
        for col in length_cols:
            p = pl.col(col) / (pl.col(total_col) + epsilon)
            # p * log(p), clipped to avoid log(0); when p=0 the term is 0
            term = p * (p + epsilon).log()
            entropy_terms.append(term)

        # Sum all terms and negate
        total_expr = entropy_terms[0]
        for term in entropy_terms[1:]:
            total_expr = total_expr + term

        return -total_expr

    def _step_drop_redundant_lengths(
        self, df: pl.DataFrame, road_cols: List[str]
    ) -> Tuple[pl.DataFrame, List[str]]:
        print(f"\nDropping individual road length columns (keeping derived features)...")

        type_length_cols = [c for c in road_cols
                            if c.startswith('road_length_') and c.endswith('_km')
                            and c != 'total_road_length_km']
        if type_length_cols:
            df = df.drop(type_length_cols)
            road_cols = [c for c in road_cols if c not in type_length_cols]
            print(f"  Dropped {len(type_length_cols)} individual length columns")
        else:
            print(f"  No individual length columns found")

        self.stats['redundant_length_columns_dropped'] = len(type_length_cols)
        return df, road_cols

    def _step_apply_scale(
        self, df: pl.DataFrame, road_cols: List[str], fit: bool = True
    ) -> Tuple[pl.DataFrame, List[str]]:
        scaler_name = "RobustScaler" if self.use_robust_scaler else "StandardScaler"
        action = "Fitting and applying" if fit else "Applying fitted"
        print(f"\n{action} {scaler_name} to road features...")

        X = df.select(road_cols).to_numpy().astype(np.float64)

        if fit:
            if self.use_robust_scaler:
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)

        # Replace columns in df
        scaled_data = {col: X_scaled[:, i] for i, col in enumerate(road_cols)}
        h3_col = df['h3_cell']

        # Rebuild: drop old road cols, add scaled versions
        non_road_cols = [c for c in df.columns if not c.startswith('road_') and c != 'h3_cell']
        result = pl.DataFrame({'h3_cell': h3_col})
        for col in non_road_cols:
            result = result.with_columns(df[col])
        for col, values in scaled_data.items():
            result = result.with_columns(pl.Series(col, values))

        print(f"  Scaled {len(road_cols)} road features")
        print(f"  Mean: {X_scaled.mean():.4f}, Std: {X_scaled.std():.4f}")
        self.stats['scaling_applied'] = scaler_name

        return result, road_cols

    def save_artifacts(self, output_dir: str):
        """Save fitted processor to disk for inference use."""
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        artifacts = {
            'processor': self,
            'output_columns': self.output_columns,
            'stats': self.stats,
        }
        with open(path / 'road_preprocessing_artifacts.pkl', 'wb') as f:
            pickle.dump(artifacts, f)

        config = {
            'zero_threshold': self.zero_threshold,
            'add_derived_features': self.add_derived_features,
            'drop_type_counts': self.drop_type_counts,
            'drop_redundant_lengths': self.drop_redundant_lengths,
            'apply_scale': self.apply_scale,
            'use_robust_scaler': self.use_robust_scaler,
            'output_columns': self.output_columns,
            'stats': self.stats,
        }
        with open(path / 'road_preprocessing_config.json', 'w') as f:
            json.dump(config, f, indent=2)

        print(f"  Saved road preprocessing artifacts to {output_dir}/")

    @staticmethod
    def load_artifacts(artifacts_path: str) -> 'RoadFeatureProcessor':
        """Load a fitted processor from disk."""
        with open(artifacts_path, 'rb') as f:
            artifacts = pickle.load(f)
        return artifacts['processor']


def print_road_statistics(df: pl.DataFrame, label: str = "Road Features"):
    """Print summary statistics for road features."""
    road_cols = [c for c in df.columns if c.startswith('road_')]

    print(f"\n{'='*60}")
    print(f"{label} Statistics")
    print(f"{'='*60}")
    print(f"  Hexagons: {len(df)}")
    print(f"  Road feature columns: {len(road_cols)}")

    if 'road_count' in df.columns:
        hexagons_with_roads = (df['road_count'] > 0).sum()
        print(f"  Hexagons with roads: {hexagons_with_roads} ({hexagons_with_roads/len(df)*100:.1f}%)")

    if 'total_road_length_km' in df.columns:
        col = df['total_road_length_km']
        print(f"\n  total_road_length_km:")
        print(f"    range [{col.min():.4f}, {col.max():.4f}]")
        print(f"    mean {col.mean():.4f}, median {col.median():.4f}")

    if 'road_density_km_per_sq_km' in df.columns:
        col = df['road_density_km_per_sq_km']
        print(f"\n  road_density_km_per_sq_km:")
        print(f"    range [{col.min():.4f}, {col.max():.4f}]")
        print(f"    mean {col.mean():.4f}")

    # Derived features summary
    derived = ['road_major_ratio', 'road_minor_ratio', 'road_intersection_density',
               'road_weighted_accessibility', 'road_type_entropy']
    for col_name in derived:
        if col_name in df.columns:
            col = df[col_name]
            print(f"\n  {col_name}:")
            print(f"    range [{col.min():.4f}, {col.max():.4f}]")
            print(f"    mean {col.mean():.4f}")


def main():
    parser = argparse.ArgumentParser(
        description='Road-specific feature preprocessing for ML pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--input', type=str, default='hexagon_road_features.csv',
        help='Input road features CSV (default: hexagon_road_features.csv)'
    )
    parser.add_argument(
        '--output', type=str, default='hexagon_road_features_processed.csv',
        help='Output processed road features CSV (default: hexagon_road_features_processed.csv)'
    )
    parser.add_argument(
        '--artifacts', type=str, default=None,
        help='Directory to save preprocessing artifacts for inference (optional)'
    )
    parser.add_argument(
        '--zero-thresh', type=float, default=0.95,
        help='Drop road type columns with >X fraction zeros (default: 0.95)'
    )
    parser.add_argument(
        '--no-derived', action='store_true',
        help='Disable derived feature generation (ratios, entropy, accessibility)'
    )
    parser.add_argument(
        '--drop-type-counts', action='store_true',
        help='Drop road_count_<type> columns (segment counts per road type)'
    )
    parser.add_argument(
        '--drop-redundant-lengths', action='store_true',
        help='Drop individual road_length_<type>_km columns after adding derived features. '
             'Requires --no-derived to be off. Reduces dimensionality significantly.'
    )
    parser.add_argument(
        '--scale', action='store_true',
        help='Apply RobustScaler to road features. Disabled by default because '
             'preprocess_multioutput_data.py already scales all features together.'
    )
    parser.add_argument(
        '--standard-scaler', action='store_true',
        help='Use StandardScaler instead of RobustScaler (only relevant with --scale)'
    )

    args = parser.parse_args()

    print("="*80)
    print("ROAD FEATURE PREPROCESSING")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Input:                  {args.input}")
    print(f"  Output:                 {args.output}")
    print(f"  Zero threshold:         {args.zero_thresh*100:.0f}%")
    print(f"  Derived features:       {not args.no_derived}")
    print(f"  Drop type counts:       {args.drop_type_counts}")
    print(f"  Drop redundant lengths: {args.drop_redundant_lengths}")
    print(f"  Apply scaling:          {args.scale}")
    if args.scale:
        print(f"  Scaler:                 {'StandardScaler' if args.standard_scaler else 'RobustScaler'}")
    print("="*80)

    # Load input
    print(f"\nLoading road features from: {args.input}")
    df = pl.read_csv(args.input)
    print(f"  Loaded {len(df)} hexagons, {len(df.columns)} columns")

    # Print before stats
    print_road_statistics(df, "Before Processing")

    # Build and run processor
    processor = RoadFeatureProcessor(
        zero_threshold=args.zero_thresh,
        add_derived_features=not args.no_derived,
        drop_type_counts=args.drop_type_counts,
        drop_redundant_lengths=args.drop_redundant_lengths,
        apply_scale=args.scale,
        use_robust_scaler=not args.standard_scaler,
    )

    df_processed = processor.fit_transform(df)

    # Print after stats
    print_road_statistics(df_processed, "After Processing")

    # Save output
    df_processed.write_csv(args.output)
    file_size = Path(args.output).stat().st_size / (1024 * 1024)
    print(f"\nProcessed road features saved to: {args.output}")
    print(f"File size: {file_size:.2f} MB")
    print(f"Columns: {len(df.columns)} -> {len(df_processed.columns)}")

    # Save artifacts if requested
    if args.artifacts:
        processor.save_artifacts(args.artifacts)


if __name__ == '__main__':
    main()
