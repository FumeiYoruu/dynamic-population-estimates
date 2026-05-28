"""Extract road network features from OpenStreetMap per hexagon."""

import requests
import time
import polars as pl
import numpy as np
from shapely.geometry import LineString, Polygon, shape, box
from shapely.ops import transform
from shapely.strtree import STRtree
import json
from typing import Dict, List, Tuple, Set
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from src.utils.h3_utils import (
    create_la_hexagon_grid,
    h3_cell_to_boundary_latlng,
    get_grid_bounding_box,
    get_config
)
from src.utils.geometry_utils import haversine_distance


# Road classifications (from most to least important)
ROAD_TYPES = {
    'motorway': 1,
    'trunk': 2,
    'primary': 3,
    'secondary': 4,
    'tertiary': 5,
    'residential': 6,
    'service': 7,
    'unclassified': 8,
    'motorway_link': 9,
    'trunk_link': 10,
    'primary_link': 11,
    'secondary_link': 12,
    'tertiary_link': 13,
    'living_street': 14,
    'pedestrian': 15,
    'track': 16,
    'footway': 17,
    'cycleway': 18,
    'path': 19,
}

# Major road types for fast mode (reduces processing time by 80%+)
MAJOR_ROAD_TYPES = {
    'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'residential',
    'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'
}


def get_overpass_query(bbox: Tuple[float, float, float, float]) -> str:
    min_lat, min_lon, max_lat, max_lon = bbox
    query = f"""
    [out:json][timeout:300];
    (
      way["highway"]({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out geom;
    """

    return query


def fetch_osm_roads(bbox: Tuple[float, float, float, float],
                    max_retries: int = 3,
                    major_roads_only: bool = True) -> List[Dict]:
    overpass_url = "https://overpass-api.de/api/interpreter"
    query = get_overpass_query(bbox)

    print(f"Fetching OSM road data for bbox: {bbox}")

    for attempt in range(max_retries):
        try:
            response = requests.post(
                overpass_url,
                data={'data': query},
                timeout=600  # 10 minute timeout
            )
            response.raise_for_status()

            data = response.json()
            roads = []

            for element in data.get('elements', []):
                if element['type'] == 'way' and 'geometry' in element:
                    coords = [(node['lon'], node['lat']) for node in element['geometry']]
                    if len(coords) < 2:
                        continue
                    highway_type = element.get('tags', {}).get('highway', 'unclassified')
                    if major_roads_only:
                        is_major = any(major_type in highway_type for major_type in MAJOR_ROAD_TYPES)
                        if not is_major:
                            continue

                    roads.append({
                        'osm_id': element['id'],
                        'highway_type': highway_type,
                        'coords': coords,
                        'tags': element.get('tags', {})
                    })

            filter_msg = " (major roads only)" if major_roads_only else ""
            print(f"Fetched {len(roads)} road segments{filter_msg}")
            return roads

        except requests.exceptions.RequestException as e:
            print(f"Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return []

    return []


def calculate_line_length_km(coords: List[Tuple[float, float]]) -> float:
    total_length = 0.0
    for i in range(len(coords) - 1):
        lon1, lat1 = coords[i]
        lon2, lat2 = coords[i + 1]
        total_length += haversine_distance(lat1, lon1, lat2, lon2)

    return total_length


def get_hexagon_polygon(h3_cell: str) -> Polygon:
    boundary = h3_cell_to_boundary_latlng(h3_cell)
    coords = [(lon, lat) for lat, lon in boundary]
    return Polygon(coords)


def calculate_road_intersection_length(line_coords: List[Tuple[float, float]],
                                       hex_polygon: Polygon) -> float:
    try:
        line = LineString(line_coords)

        if not line.is_valid:
            return 0.0

        # Find intersection
        intersection = line.intersection(hex_polygon)

        if intersection.is_empty:
            return 0.0

        if intersection.geom_type == 'LineString':
            coords = list(intersection.coords)
            return calculate_line_length_km(coords)
        elif intersection.geom_type == 'MultiLineString':
            total_length = 0.0
            for line_segment in intersection.geoms:
                coords = list(line_segment.coords)
                total_length += calculate_line_length_km(coords)
            return total_length
        else:
            return 0.0

    except Exception as e:
        print(f"Error calculating intersection: {e}")
        return 0.0


def process_hexagon_batch(args: Tuple[List[str], List[Dict]]) -> List[Dict]:
    hexagons, roads = args
    results = []

    for h3_cell in hexagons:
        hex_polygon = get_hexagon_polygon(h3_cell)

        features = {
            'h3_cell': h3_cell,
            'total_road_length_km': 0.0,
            'road_count': 0,
        }
        for road_type in ROAD_TYPES.keys():
            features[f'road_length_{road_type}_km'] = 0.0
            features[f'road_count_{road_type}'] = 0

        for road in roads:
            intersection_length = calculate_road_intersection_length(
                road['coords'],
                hex_polygon
            )

            if intersection_length > 0:
                highway_type = road['highway_type']
                base_type = highway_type
                for known_type in ROAD_TYPES.keys():
                    if known_type in highway_type:
                        base_type = known_type
                        break
                features['total_road_length_km'] += intersection_length
                features['road_count'] += 1
                if base_type in ROAD_TYPES:
                    features[f'road_length_{base_type}_km'] += intersection_length
                    features[f'road_count_{base_type}'] += 1

        hex_area_sq_km = 0.737293  # res 8 hexagon area in sq km
        features['road_density_km_per_sq_km'] = (
            features['total_road_length_km'] / hex_area_sq_km
        )

        results.append(features)

    return results


def extract_road_features(hexagon_grid: Set[str],
                         n_workers: int = 4,
                         major_roads_only: bool = True) -> pl.DataFrame:
    print(f"Processing {len(hexagon_grid)} hexagons...")
    bbox = get_grid_bounding_box(hexagon_grid)
    roads = fetch_osm_roads(bbox, major_roads_only=major_roads_only)

    if not roads:
        print("Warning: No road data fetched.")
        return pl.DataFrame()

    hexagon_list = list(hexagon_grid)
    batch_size = max(1, len(hexagon_list) // (n_workers * 4))
    batches = [hexagon_list[i:i + batch_size] for i in range(0, len(hexagon_list), batch_size)]

    all_results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(process_hexagon_batch, (batch, roads)): i for i, batch in enumerate(batches)}
        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                all_results.extend(future.result())
            except Exception as e:
                print(f"Error processing batch: {e}")

    if not all_results:
        return pl.DataFrame()

    df = pl.DataFrame(all_results)
    print(f"  {len(df)} hexagons, {(df['road_count'] > 0).sum()} with roads, {df['total_road_length_km'].sum():.2f} km total")
    return df


def save_road_features(df: pl.DataFrame, output_path: str):
    df.write_csv(output_path)
    print(f"Saved to {output_path} ({Path(output_path).stat().st_size / (1024*1024):.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description='Extract road network features from OpenStreetMap')
    parser.add_argument('--output', type=str, default='hexagon_road_features.csv')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--all-roads', action='store_true', help='Include all road types (default: major roads only)')

    args = parser.parse_args()
    major_roads_only = not args.all_roads

    config = get_config()
    print(f"Region: {config.name}, {'major roads only' if major_roads_only else 'all road types'}")

    hexagon_grid = create_la_hexagon_grid()
    print(f"Grid: {len(hexagon_grid)} hexagons")

    road_features_df = extract_road_features(hexagon_grid, n_workers=args.workers, major_roads_only=major_roads_only)

    if not road_features_df.is_empty():
        save_road_features(road_features_df, args.output)
    else:
        print("No road features extracted. Check API connectivity.")


if __name__ == '__main__':
    main()
