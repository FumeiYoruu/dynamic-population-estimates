"""Centralized geographic configuration. To change region, modify ACTIVE_REGION."""

from typing import NamedTuple, Set, Optional
import h3


class RegionConfig(NamedTuple):
    name: str
    center_lat: float
    center_lon: float
    resolution: int
    k_rings: int
    description: str = ""

    @property
    def center(self) -> tuple[float, float]:
        return (self.center_lat, self.center_lon)

    def create_hexagon_grid(self) -> Set[str]:
        try:
            center_cell = h3.latlng_to_cell(self.center_lat, self.center_lon, self.resolution)
        except AttributeError:
            center_cell = h3.geo_to_h3(self.center_lat, self.center_lon, self.resolution)

        try:
            hexagons = h3.grid_disk(center_cell, self.k_rings)
        except AttributeError:
            hexagons = h3.k_ring(center_cell, self.k_rings)  # type: ignore

        return set(hexagons) if not isinstance(hexagons, set) else hexagons

    def get_bounding_box(self) -> tuple[float, float, float, float]:
        hexagons = self.create_hexagon_grid()
        all_lats = []
        all_lons = []

        for hex_id in hexagons:
            try:
                boundary = h3.cell_to_boundary(hex_id)
            except AttributeError:
                boundary = h3.h3_to_geo_boundary(hex_id, geo_json=False)

            for lat, lon in boundary:
                all_lats.append(lat)
                all_lons.append(lon)

        return (min(all_lats), max(all_lats), min(all_lons), max(all_lons))

    def approximate_radius_km(self) -> float:
        # Approximate edge length in km for each resolution
        edge_lengths = {
            7: 1.22,
            8: 0.461,
            9: 0.174,
            10: 0.065,
        }

        edge_length = edge_lengths.get(self.resolution, 0.461)
        return self.k_rings * edge_length


REGIONS = {
    "la_metro": RegionConfig(
        name="la_metro",
        center_lat=34.0522,
        center_lon=-118.2437,
        resolution=8,
        k_rings=60,
        description="Los Angeles metro area (original configuration)"
    ),

    "la_extended": RegionConfig(
        name="la_extended",
        center_lat=34.0522,
        center_lon=-118.2437,
        resolution=8,
        k_rings=120,
        description="Extended Los Angeles area (~55 km radius)"
    ),

    "california": RegionConfig(
        name="california",
        center_lat=36.7783,
        center_lon=-119.4179,
        resolution=7,
        k_rings=150,
        description="California statewide (lower resolution for broader coverage)"
    ),

    "san_francisco": RegionConfig(
        name="san_francisco",
        center_lat=37.7749,
        center_lon=-122.4194,
        resolution=8,
        k_rings=60,
        description="San Francisco Bay Area"
    ),

    "las_vegas": RegionConfig(
        name="las_vegas",
        center_lat=36.1699,
        center_lon=-115.1398,
        resolution=8,
        k_rings=60,
        description="Las Vegas metro area"
    ),

    "san_diego": RegionConfig(
        name="san_diego",
        center_lat=32.7157,
        center_lon=-117.1611,
        resolution=8,
        k_rings=60,
        description="San Diego metro area"
    ),

    "custom": RegionConfig(
        name="custom",
        center_lat=34.0522,
        center_lon=-118.2437,
        resolution=8,
        k_rings=60,
        description="Custom region (modify as needed)"
    ),
}


# Change this to switch the active region for all scripts
ACTIVE_REGION = "la_metro"


def get_region_config(region_name: Optional[str] = None) -> RegionConfig:
    name = region_name or ACTIVE_REGION

    if name not in REGIONS:
        available = ", ".join(REGIONS.keys())
        raise ValueError(
            f"Region '{name}' not found. Available regions: {available}"
        )

    return REGIONS[name]


def list_available_regions() -> None:
    print("Available Regions:")
    print("=" * 80)
    for name, config in REGIONS.items():
        active = " (ACTIVE)" if name == ACTIVE_REGION else ""
        print(f"\n{name}{active}")
        print(f"  Center: ({config.center_lat}, {config.center_lon})")
        print(f"  Resolution: {config.resolution}, K-rings: {config.k_rings}")
        print(f"  Approximate radius: {config.approximate_radius_km():.1f} km")
        print(f"  Description: {config.description}")
    print("\n" + "=" * 80)
    print(f"Current active region: {ACTIVE_REGION}")


def get_center() -> tuple[float, float]:
    return get_region_config().center


def get_resolution() -> int:
    return get_region_config().resolution


def get_k_rings() -> int:
    return get_region_config().k_rings


RESOLUTION = get_resolution()
LA_CENTER_LAT = get_center()[0]
LA_CENTER_LON = get_center()[1]
K_RINGS = get_k_rings()


if __name__ == "__main__":
    list_available_regions()
    config = get_region_config()
    hexagons = config.create_hexagon_grid()
    bbox = config.get_bounding_box()
    print(f"\nRegion: {config.name}, Center: {config.center}, Resolution: {config.resolution}")
    print(f"K-rings: {config.k_rings}, Radius: {config.approximate_radius_km():.1f} km")
    print(f"Hexagons: {len(hexagons):,}, Bbox: lat [{bbox[0]:.4f}, {bbox[1]:.4f}] lon [{bbox[2]:.4f}, {bbox[3]:.4f}]")
