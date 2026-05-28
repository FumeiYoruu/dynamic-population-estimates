"""Geometry utility functions for calculating line-hexagon intersections."""

import h3
from math import radians, cos, sin, asin, sqrt
from shapely.geometry import LineString, Polygon, Point


def haversine_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return 6371 * c


def get_hexagon_polygon(h3_cell):
    """Get shapely Polygon for an H3 hexagon (lon, lat order for shapely)."""
    boundary = h3.cell_to_boundary(h3_cell)
    coords = [(lon, lat) for lat, lon in boundary]
    return Polygon(coords)


def line_hexagon_intersection_distance(lat1, lon1, lat2, lon2, h3_cell):
    """Distance in km traveled within a hexagon along a line. Returns 0 if no intersection."""
    line = LineString([(lon1, lat1), (lon2, lat2)])
    hex_polygon = get_hexagon_polygon(h3_cell)
    intersection = line.intersection(hex_polygon)

    if intersection.is_empty:
        return 0.0

    if intersection.geom_type == 'LineString':
        coords = list(intersection.coords)
        if len(coords) >= 2:
            start_lon, start_lat = coords[0]
            end_lon, end_lat = coords[-1]
            return haversine_distance(start_lat, start_lon, end_lat, end_lon)

    elif intersection.geom_type == 'MultiLineString':
        total_distance = 0.0
        for segment in intersection.geoms:
            coords = list(segment.coords)
            if len(coords) >= 2:
                start_lon, start_lat = coords[0]
                end_lon, end_lat = coords[-1]
                total_distance += haversine_distance(start_lat, start_lon, end_lat, end_lon)
        return total_distance

    return 0.0
