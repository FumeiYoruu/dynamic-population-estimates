"""Merge POI features with road network features."""

import polars as pl
import argparse
from pathlib import Path


def load_poi_features(poi_path: str) -> pl.DataFrame:
    df = pl.read_csv(poi_path)
    print(f"Loaded POI: {len(df)} hexagons, {len(df.columns)} features")
    return df


def load_road_features(road_path: str) -> pl.DataFrame:
    df = pl.read_csv(road_path)
    print(f"Loaded roads: {len(df)} hexagons, {len(df.columns)} features")
    return df


def merge_features(poi_df: pl.DataFrame, road_df: pl.DataFrame) -> pl.DataFrame:
    if 'h3_cell' not in poi_df.columns:
        raise ValueError("POI DataFrame must have 'h3_cell' column")
    if 'h3_cell' not in road_df.columns:
        raise ValueError("Road DataFrame must have 'h3_cell' column")

    merged_df = poi_df.join(road_df, on='h3_cell', how='outer')

    for col in merged_df.columns:
        if col != 'h3_cell' and merged_df[col].dtype in [pl.Float64, pl.Float32, pl.Int64, pl.Int32]:
            merged_df = merged_df.with_columns(pl.col(col).fill_null(0.0))

    print(f"  Merged: {len(merged_df)} hexagons, {len(merged_df.columns) - 1} features")
    return merged_df


def main():
    parser = argparse.ArgumentParser(description='Merge POI and road features for ML training')
    parser.add_argument('--poi', type=str, default='la_hexagon_poi_counts.csv')
    parser.add_argument('--roads', type=str, default='hexagon_road_features.csv')
    parser.add_argument('--output', type=str, default='hexagon_combined_features.csv')

    args = parser.parse_args()

    poi_df = load_poi_features(args.poi)
    road_df = load_road_features(args.roads)
    merged_df = merge_features(poi_df, road_df)
    merged_df.write_csv(args.output)
    file_size = Path(args.output).stat().st_size / (1024*1024)
    print(f"Saved to: {args.output} ({file_size:.2f} MB)")


if __name__ == '__main__':
    main()
