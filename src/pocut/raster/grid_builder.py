import json
import math
from typing import Any, ClassVar

import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.core.spatial import SpatialConfig


class CommonGridBuilder:
    """Build and save the common analysis grid for all predictors."""

    AOI_PATH: ClassVar[str] = "data/processed/aoi/aoi_focus.geojson"
    GRID_FILENAME: ClassVar[str] = "common_grid.json"
    GRID_VERSION: ClassVar[int] = 1

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.spatial = SpatialConfig.from_project_config(config.spatial)

        if self.spatial.resolution is None:
            raise ValueError("Spatial resolution must be defined in project config.")

    def build(self) -> dict[str, Any]:
        """Build the common grid from the projected AOI bounds."""

        aoi_path = self.config.resolve_path(self.AOI_PATH)

        if not aoi_path.is_file():
            raise FileNotFoundError(f"AOI file not found: {aoi_path}")

        aoi = gpd.read_file(aoi_path)

        if aoi.empty:
            raise ValueError("AOI contains no features.")

        if aoi.crs is None:
            raise ValueError("AOI CRS is undefined.")

        if not aoi.geometry.is_valid.all():
            raise ValueError("AOI contains invalid geometries.")

        aoi = aoi.to_crs(self.spatial.crs)

        min_x, min_y, max_x, max_y = aoi.total_bounds
        resolution = self.spatial.resolution

        if resolution is None:
            raise ValueError("Spatial resolution must be defined in project config.")

        inverse_resolution = np.divide(1.0, resolution)

        origin_x = np.multiply(
            math.floor(np.multiply(min_x, inverse_resolution)),
            resolution,
        )

        origin_y = np.multiply(
            math.ceil(np.multiply(max_y, inverse_resolution)),
            resolution,
        )

        width = math.ceil(
            np.multiply(
                np.subtract(max_x, origin_x),
                inverse_resolution,
            )
        )

        height = math.ceil(
            np.multiply(
                np.subtract(origin_y, min_y),
                inverse_resolution,
            )
        )

        max_x_grid = np.add(origin_x, np.multiply(width, resolution))
        min_y_grid = np.subtract(origin_y, np.multiply(height, resolution))

        transform = from_origin(
            origin_x,
            origin_y,
            resolution,
            resolution,
        )

        return {
            "schema_version": self.GRID_VERSION,
            "crs": self.spatial.crs,
            "resolution": resolution,
            "nodata": self.spatial.nodata,
            "transform": list(transform)[:6],
            "width": int(width),
            "height": int(height),
            "pixel_count": int(np.multiply(width, height)),
            "bounds": [
                float(origin_x),
                float(min_y_grid),
                float(max_x_grid),
                float(origin_y),
            ],
            "aoi_source": self.AOI_PATH,
        }

    def save(self) -> dict[str, Any]:
        """Build and save the common grid specification."""

        grid = self.build()

        output_dir = self.paths.create("alignment")
        output_path = output_dir / self.GRID_FILENAME

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(grid, file, indent=4)

        grid["output_path"] = str(output_path)

        return grid
