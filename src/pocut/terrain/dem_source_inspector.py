"""Inspect DEM source metadata and spatial coverage."""

import json
from pathlib import Path
from typing import Any, ClassVar

import ee
import geopandas as gpd

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.core.spatial import SpatialConfig
from pocut.gee.gee_initializer import GEEInitializer


class DEMSourceInspector:
    """Inspect configured DEM sources against the primary AOI."""

    AOI_RELATIVE_PATH: ClassVar[Path] = Path("data/processed/aoi/aoi_focus.geojson")

    SUPPORTED_ASSET_TYPES: ClassVar[tuple[str, ...]] = (
        "IMAGE",
        "IMAGE_COLLECTION",
    )

    DEFAULT_MAX_ERROR: ClassVar[float] = 1.0

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.spatial = SpatialConfig.from_project_config(config.spatial)

        self.ee = GEEInitializer(config).initialize()
        self.aoi = self._load_aoi()

    def _load_aoi(self) -> ee.Geometry:
        """Load the primary AOI and convert it to an EE geometry."""
        aoi_path = self.config.resolve_path(self.AOI_RELATIVE_PATH)

        if not aoi_path.exists():
            raise FileNotFoundError(f"Primary AOI not found: {aoi_path}")

        gdf = gpd.read_file(aoi_path)

        if gdf.empty:
            raise ValueError("Primary AOI is empty.")

        if gdf.crs is None:
            raise ValueError("Primary AOI has no CRS.")

        gdf = gdf.to_crs("EPSG:4326")
        geometry = gdf.geometry.union_all()

        if geometry.is_empty or not geometry.is_valid:
            raise ValueError("Primary AOI geometry is invalid.")

        return self.ee.Geometry(json.loads(json.dumps(geometry.__geo_interface__)))

    def inspect_source(
        self,
        source_name: str,
        source_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Inspect a configured DEM source."""
        asset_id = source_config.get("asset_id")

        if not isinstance(asset_id, str) or not asset_id.strip():
            raise ValueError(f"Missing asset_id for DEM source: {source_name}")

        asset = self.ee.data.getAsset(asset_id)
        asset_type = asset.get("type")

        if asset_type not in self.SUPPORTED_ASSET_TYPES:
            raise TypeError(f"Unsupported asset type for {source_name}: {asset_type}")

        if asset_type == "IMAGE":
            image = self.ee.Image(asset_id)
            image_count = 1
            footprint = image.geometry()

        else:
            collection = self.ee.ImageCollection(asset_id).filterBounds(self.aoi)

            image_count = collection.size().getInfo()

            if image_count == 0:
                raise ValueError(f"No DEM images intersect the AOI: {asset_id}")

            # Use an original tile, not the mosaic projection.
            image = self.ee.Image(collection.first())

            # Union of footprints from tiles intersecting the AOI.
            footprint = collection.geometry(self.DEFAULT_MAX_ERROR)

        band_names = image.bandNames().getInfo()

        if not band_names:
            raise ValueError(f"No bands found in DEM source: {source_name}")

        band_name = source_config.get(
            "band",
            band_names[0],
        )

        if band_name not in band_names:
            raise ValueError(
                f"Band '{band_name}' not found in {source_name}. "
                f"Available bands: {band_names}"
            )

        dem_band = image.select(band_name)
        projection = dem_band.projection().getInfo()
        nominal_scale = dem_band.projection().nominalScale().getInfo()

        aoi_area = self.aoi.area(self.DEFAULT_MAX_ERROR)

        intersection = self.aoi.intersection(
            footprint,
            self.DEFAULT_MAX_ERROR,
        )

        coverage_area = intersection.area(self.DEFAULT_MAX_ERROR)

        coverage = self.ee.Dictionary(
            {
                "aoi_area_m2": aoi_area,
                "coverage_area_m2": coverage_area,
            }
        ).getInfo()

        aoi_area_m2 = float(coverage["aoi_area_m2"])
        coverage_area_m2 = float(coverage["coverage_area_m2"])

        coverage_percent = (
            coverage_area_m2 / aoi_area_m2 * 100 if aoi_area_m2 > 0 else 0.0
        )

        return {
            "name": source_name,
            "asset_id": asset_id,
            "asset_type": asset_type,
            "image_count": image_count,
            "bands": band_names,
            "selected_band": band_name,
            "native_crs": projection.get("crs"),
            "native_transform": projection.get("transform"),
            "nominal_scale_m": nominal_scale,
            "aoi_area_km2": aoi_area_m2 / 1_000_000,
            "coverage_area_km2": coverage_area_m2 / 1_000_000,
            "coverage_percent": coverage_percent,
            "covers_entire_aoi": coverage_percent >= 99.99,
        }

    def run(self) -> dict[str, Any]:
        """Inspect primary and fallback DEM sources."""
        dem_config = self.config.dem

        primary = self.inspect_source(
            "primary",
            dem_config["primary"],
        )

        fallback = None

        if dem_config.get("fallback_enabled", False):
            fallback = self.inspect_source(
                "fallback",
                dem_config["fallback"],
            )

        return {
            "primary": primary,
            "fallback": fallback,
        }
