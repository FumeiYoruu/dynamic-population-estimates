"""
Download POI data from Overture Maps for a specific geographic region.

Usage:
    python -m src.feature_extraction.download_overture_pois --region san_francisco --output sf.geojson
    python -m src.feature_extraction.download_overture_pois --bbox "37.7,-122.5,37.8,-122.4" --output custom.geojson
"""

import json
import argparse
from pathlib import Path
from src.config import get_region_config, REGIONS


def download_overture_pois_bbox(min_lat, min_lon, max_lat, max_lon, output_file):
    print(f"Downloading POI data: lat [{min_lat}, {max_lat}], lon [{min_lon}, {max_lon}]")

    try:
        import duckdb
        print("DuckDB found. Attempting direct download...")
        download_with_duckdb(min_lat, min_lon, max_lat, max_lon, output_file)
    except ImportError:
        print("DuckDB not installed. Install with: pip install duckdb")


def download_with_duckdb(min_lat, min_lon, max_lat, max_lon, output_file):
    """Download POI data using DuckDB spatial queries from Azure Blob Storage."""
    import duckdb

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; INSTALL azure; LOAD azure;")

    overture_release = "2025-10-22.0"
    azure_path = f"az://overturemapswestus2.blob.core.windows.net/release/{overture_release}/theme=places/type=place/*"

    print(f"Querying Overture Maps release {overture_release} for bbox [{min_lat}, {min_lon}] to [{max_lat}, {max_lon}]")

    query = f"""
    COPY (
        SELECT id, names, categories, ST_AsGeoJSON(geometry) as geometry, confidence
        FROM read_parquet('{azure_path}')
        WHERE bbox.xmin >= {min_lon} AND bbox.xmax <= {max_lon}
            AND bbox.ymin >= {min_lat} AND bbox.ymax <= {max_lat}
    ) TO '{output_file}' (FORMAT JSON, ARRAY true);
    """

    print("Downloading from Azure... (may take several minutes)")
    try:
        con.execute(query)

        with open(output_file, 'r') as f:
            data = json.load(f)

        features = []
        for item in data:
            geometry = item["geometry"]
            if isinstance(geometry, str):
                geometry = json.loads(geometry)
            features.append({
                "type": "Feature",
                "properties": {
                    "id": item["id"],
                    "names": item["names"],
                    "categories": item["categories"],
                    "confidence": item.get("confidence", 0)
                },
                "geometry": geometry
            })

        with open(output_file, 'w') as f:
            json.dump({"type": "FeatureCollection", "features": features}, f)

        print(f"Downloaded {len(features)} POIs to {output_file}")

    except Exception as e:
        print(f"Error downloading data: {e}")

    con.close()


def download_for_region(region_name, output_file):
    if region_name not in REGIONS:
        print(f"Error: Unknown region '{region_name}'. Available: {', '.join(REGIONS.keys())}")
        return

    config = get_region_config(region_name)
    bbox = config.get_bounding_box()
    valid_cells = config.create_hexagon_grid()

    print(f"Region: {region_name}, {len(valid_cells)} hexagons, bbox: {bbox}")

    bbox_min_lat, bbox_max_lat, bbox_min_lon, bbox_max_lon = bbox
    lat_range = bbox_max_lat - bbox_min_lat
    lon_range = bbox_max_lon - bbox_min_lon
    padding = 0.05

    min_lat = bbox_min_lat - (lat_range * padding)
    max_lat = bbox_max_lat + (lat_range * padding)
    min_lon = bbox_min_lon - (lon_range * padding)
    max_lon = bbox_max_lon + (lon_range * padding)

    download_overture_pois_bbox(min_lat, min_lon, max_lat, max_lon, output_file)


def main():
    parser = argparse.ArgumentParser(
        description="Download POI data from Overture Maps",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        '--region',
        help='Predefined region name (e.g., san_francisco, las_vegas)'
    )
    parser.add_argument(
        '--bbox',
        help='Custom bounding box: "min_lat,min_lon,max_lat,max_lon"'
    )
    parser.add_argument(
        '--output',
        default='pois.geojson',
        help='Output GeoJSON file (default: pois.geojson)'
    )
    parser.add_argument(
        '--list-regions',
        action='store_true',
        help='List available predefined regions'
    )

    args = parser.parse_args()

    if args.list_regions:
        print("Available regions:")
        for name, config in REGIONS.items():
            print(f"  {name:20s} - {config.description}")
        return

    if not args.region and not args.bbox:
        parser.error("Either --region or --bbox must be specified")

    if args.region and args.bbox:
        parser.error("Cannot specify both --region and --bbox")

    output_path = Path(args.output)

    if args.region:
        download_for_region(args.region, output_path)
    else:
        # Parse bounding box
        try:
            min_lat, min_lon, max_lat, max_lon = map(float, args.bbox.split(','))
            download_overture_pois_bbox(min_lat, min_lon, max_lat, max_lon, output_path)
        except ValueError:
            parser.error("Invalid bbox format. Use: min_lat,min_lon,max_lat,max_lon")


if __name__ == '__main__':
    main()
