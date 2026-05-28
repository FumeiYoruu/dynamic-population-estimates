#!/usr/bin/env python3
"""Count POI types per hexagon from GeoJSON data."""

import json
import argparse
import polars as pl
from pathlib import Path
from src.utils.h3_utils import (
    h3_latlng_to_cell,
    create_la_hexagon_grid,
    RESOLUTION,
    get_config
)


def process_poi_data(geojson_path, output_prefix='poi'):
    config = get_config()
    print(f"Region: center=({config.center_lat}, {config.center_lon}), res={config.resolution}, k={config.k_rings}")
    print(f"Loading POI data from {geojson_path}...")

    with open(geojson_path, 'r') as f:
        geojson_data = json.load(f)

    print(f"Loaded {len(geojson_data['features'])} POI features")
    valid_cells = create_la_hexagon_grid()
    print(f"Hexagon grid: {len(valid_cells)} cells")

    poi_data = []
    skipped_count = 0

    for feature in geojson_data['features']:
        try:
            geometry = feature['geometry']
            if geometry['type'] != 'Point':
                skipped_count += 1
                continue

            lng, lat = geometry['coordinates']

            h3_cell = h3_latlng_to_cell(lat, lng, RESOLUTION)

            if h3_cell not in valid_cells:
                skipped_count += 1
                continue

            properties = feature['properties']
            primary_category = properties.get('categories', {}).get('primary', 'unknown')

            poi_record = {
                'poi_id': properties.get('id', 'unknown'),
                'name': properties.get('names', {}).get('primary', 'Unknown'),
                'category': primary_category,
                'category_type': 'primary',
                'latitude': lat,
                'longitude': lng,
                'h3_cell': h3_cell
            }
            poi_data.append(poi_record)

            alternate_categories = properties.get('categories', {}).get('alternate', [])
            if alternate_categories:
                for alt_category in alternate_categories:
                    alt_record = {
                        'poi_id': properties.get('id', 'unknown'),
                        'name': properties.get('names', {}).get('primary', 'Unknown'),
                        'category': alt_category,
                        'category_type': 'alternate',
                        'latitude': lat,
                        'longitude': lng,
                        'h3_cell': h3_cell
                    }
                    poi_data.append(alt_record)

        except (KeyError, IndexError, TypeError) as e:
            print(f"Error processing POI: {e}")
            skipped_count += 1
            continue

    print(f"Processed {len(poi_data)} POI-category pairs, skipped {skipped_count}")

    if not poi_data:
        print("ERROR: No POIs found within the hexagon grid. Check region config and GeoJSON overlap.")
        return

    df_pois = pl.DataFrame(poi_data)

    print(f"POI records: {len(df_pois)}, unique: {df_pois['poi_id'].n_unique()}, hexagons: {df_pois['h3_cell'].n_unique()}/{len(valid_cells)}")

    hexagon_category_counts = df_pois.group_by(['h3_cell', 'category']).agg([
        pl.col('poi_id').n_unique().alias('poi_count'),
        pl.col('name').unique().alias('poi_names')
    ])

    all_categories = sorted(df_pois['category'].unique().to_list())
    print(f"Found {len(all_categories)} unique POI categories")

    hexagon_summaries = []

    for hexagon in valid_cells:
        # Get POI data for this hexagon
        hex_data = hexagon_category_counts.filter(pl.col('h3_cell') == hexagon)

        if len(hex_data) == 0:
            # No POIs in this hexagon
            summary = {'h3_cell': hexagon}
            for category in all_categories:
                summary[f'count_{category}'] = 0
        else:
            summary = {'h3_cell': hexagon}

            # Count each category
            category_counts = {row['category']: row['poi_count'] for row in hex_data.to_dicts()}

            for category in all_categories:
                summary[f'count_{category}'] = category_counts.get(category, 0)

        hexagon_summaries.append(summary)

    df_hexagon_poi_counts = pl.DataFrame(hexagon_summaries)

    category_totals = [{'category': cat, 'total_count': df_hexagon_poi_counts[f'count_{cat}'].sum()} for cat in all_categories]
    category_totals_df = pl.DataFrame(category_totals).sort('total_count', descending=True)

    poi_output_file = f'{output_prefix}_hexagon_pois_detailed.csv'
    df_pois.write_csv(poi_output_file)
    counts_output_file = f'{output_prefix}_hexagon_poi_counts.csv'
    df_hexagon_poi_counts.write_csv(counts_output_file)
    summary_output_file = f'{output_prefix}_poi_category_summary.csv'
    category_totals_df.write_csv(summary_output_file)
    print(f"Saved: {poi_output_file}, {counts_output_file}, {summary_output_file}")

    diversity_data = []
    for hexagon_data in df_hexagon_poi_counts.to_dicts():
        h3_cell = hexagon_data['h3_cell']

        # Calculate total POIs for this hexagon
        total_pois = sum(hexagon_data.get(f'count_{category}', 0) for category in all_categories)

        # Count how many categories have > 0 POIs
        categories_present = sum(1 for category in all_categories
                               if hexagon_data.get(f'count_{category}', 0) > 0)

        diversity_data.append({
            'h3_cell': h3_cell,
            'total_pois': total_pois,
            'category_diversity': categories_present
        })

    df_diversity = pl.DataFrame(diversity_data)

    diversity_output_file = f'{output_prefix}_hexagon_poi_diversity.csv'
    df_diversity.write_csv(diversity_output_file)
    print(f"Saved: {diversity_output_file}")

    hexagons_with_any_pois = df_hexagon_poi_counts.filter(
        pl.sum_horizontal([pl.col(f'count_{cat}') for cat in all_categories]) > 0
    ).height
    print(f"Done: {len(df_pois)} POI records, {len(all_categories)} categories, {hexagons_with_any_pois}/{len(valid_cells)} hexagons with POIs")

    return {
        'pois_detailed': poi_output_file,
        'poi_counts': counts_output_file,
        'category_summary': summary_output_file,
        'diversity': diversity_output_file
    }


def main():
    parser = argparse.ArgumentParser(description="Count POI types per hexagon from GeoJSON data")
    parser.add_argument('--input', required=True, help='Input GeoJSON file containing POI data')
    parser.add_argument('--prefix', default='poi', help='Prefix for output files (default: poi)')

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        return 1

    process_poi_data(input_path, args.prefix)
    return 0


if __name__ == '__main__':
    exit(main())
