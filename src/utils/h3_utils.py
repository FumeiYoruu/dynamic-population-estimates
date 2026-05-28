import h3
from typing import Set, Optional

from src.config import get_region_config


def h3_latlng_to_cell(lat, lng, res):
    try:
        return h3.latlng_to_cell(lat, lng, res)
    except AttributeError:
        return h3.geo_to_h3(lat, lng, res)

def h3_grid_disk(center_cell, k):
    try:
        return set(h3.grid_disk(center_cell, k))
    except AttributeError:
        return set(h3.k_ring(center_cell, k))

def h3_cell_to_boundary_latlng(cell):
    try:
        pts = h3.cell_to_boundary(cell)
    except AttributeError:
        pts = h3.h3_to_geo_boundary(cell, geo_json=False)
    return [(float(lat), float(lng)) for (lat, lng) in pts]

def get_hexagon_center(cell):
    try:
        lat, lng = h3.cell_to_latlng(cell)
    except AttributeError:
        lat, lng = h3.h3_to_geo(cell)
    return lat, lng

def get_config(region_name: Optional[str] = None):
    return get_region_config(region_name)

_config = get_region_config()
CENTER_LAT, CENTER_LNG = _config.center
RESOLUTION = _config.resolution
K_RINGS = _config.k_rings

def create_la_hexagon_grid(region_name: Optional[str] = None) -> Set[str]:
    """Create the hexagon grid for the active region (name kept for backward compatibility)."""
    return get_region_config(region_name).create_hexagon_grid()

def get_grid_bounding_box(cells):
    all_boundaries = []
    for cell in cells:
        boundary = h3_cell_to_boundary_latlng(cell)
        all_boundaries.extend(boundary)

    min_lat = min(lat for lat, lng in all_boundaries)
    max_lat = max(lat for lat, lng in all_boundaries)
    min_lng = min(lng for lat, lng in all_boundaries)
    max_lng = max(lng for lat, lng in all_boundaries)

    return min_lat, min_lng, max_lat, max_lng