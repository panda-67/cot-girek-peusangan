"""Water feature preprocessing and distance-to-water predictor generation."""

import json
import math
from pathlib import Path
from typing import Any, ClassVar

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box
from shapely.ops import unary_union

from pocut.core.config import ProjectConfig
from pocut.core.logger import PocutLogger
from pocut.core.paths import PathManager


class WaterFeatureProcessor:
    """Select hydrographic features and generate distance-to-water raster."""

    AOI_RELATIVE_PATH: ClassVar[Path] = Path("data/processed/aoi/aoi_focus.geojson")

    SOURCE_FILENAME_TEMPLATE: ClassVar[str] = "{source_key}_water_lines.geojson"

    OUTPUT_DIRECTORY: ClassVar[str] = "water"
    VECTOR_FILENAME: ClassVar[str] = "water_features.geojson"
    RASTER_FILENAME: ClassVar[str] = "distance_to_water.tif"
    REPORT_FILENAME: ClassVar[str] = "water_processing_validation.json"

    REQUIRED_FIELDS: ClassVar[tuple[str, ...]] = (
        "OBJECTID",
        "KODE_UNSUR",
        "NAMA_UNSUR",
    )

    OUTPUT_DTYPE: ClassVar[str] = "float32"
    COMPRESSION: ClassVar[str] = "deflate"
    PREDICTOR: ClassVar[int] = 3

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.logger = PocutLogger.get_logger(self.paths.get("logs"))

        self.analysis_crs = self.config.spatial["crs"]
        self.nodata = float(self.config.spatial["nodata"])
        self.grid = self._load_grid()

        categories = self.config.water_features.get("analysis_categories")

        if not isinstance(categories, list) or not categories:
            raise ValueError(
                "water_features.analysis_categories must be a non-empty list."
            )

        self.analysis_categories = {str(category) for category in categories}

    def _load_grid(self) -> dict[str, Any]:
        """Load and validate the project common grid."""

        grid_path = self.paths.get("alignment") / "common_grid.json"

        if not grid_path.is_file():
            raise FileNotFoundError(f"Common grid specification not found: {grid_path}")

        with grid_path.open("r", encoding="utf-8") as file:
            grid = json.load(file)

        required = (
            "crs",
            "resolution",
            "nodata",
            "transform",
            "width",
            "height",
            "bounds",
        )

        missing = [key for key in required if key not in grid]

        if missing:
            raise ValueError(f"Common grid is missing keys: {missing}")

        if grid["crs"] != self.analysis_crs:
            raise ValueError("Common grid CRS does not match project CRS.")

        if grid["resolution"] != self.config.spatial["resolution"]:
            raise ValueError("Common grid resolution does not match project config.")

        if grid["nodata"] != self.config.spatial["nodata"]:
            raise ValueError("Common grid NoData does not match project config.")

        if len(grid["transform"]) != 6 or len(grid["bounds"]) != 4:
            raise ValueError("Invalid common grid transform or bounds.")

        return grid

    def _load_aoi(self) -> Any:
        """Load AOI geometry in the analysis CRS."""

        aoi_path = self.config.resolve_path(self.AOI_RELATIVE_PATH)

        if not aoi_path.is_file():
            raise FileNotFoundError(f"AOI file not found: {aoi_path}")

        aoi = gpd.read_file(aoi_path)

        if aoi.empty or aoi.crs is None:
            raise ValueError("AOI is empty or has no CRS.")

        aoi = aoi.to_crs(self.analysis_crs)

        geometries = [
            geometry
            for geometry in aoi.geometry
            if geometry is not None and not geometry.is_empty and geometry.is_valid
        ]

        if not geometries:
            raise ValueError("AOI contains no valid geometries.")

        return unary_union(geometries)

    def _load_source_frames(self) -> list[gpd.GeoDataFrame]:
        """Load enabled raw BIG water line datasets."""

        frames = []
        sources = self.config.water_features.get("sources", {})

        if not isinstance(sources, dict):
            raise ValueError("Invalid water source configuration.")

        for source_key, source_config in sources.items():
            if not source_config.get("enabled", False):
                continue

            layers = source_config.get("layers", {})

            if "water_lines" not in layers:
                continue

            filename = self.SOURCE_FILENAME_TEMPLATE.format(source_key=source_key)
            source_path = self.paths.get("raw_water") / filename

            if not source_path.is_file():
                raise FileNotFoundError(f"Raw water dataset not found: {source_path}")

            self.logger.info("Reading water source: %s", source_path)

            frame = gpd.read_file(source_path)

            if frame.empty:
                self.logger.warning(
                    "Water source contains no features: %s",
                    source_key,
                )
                continue

            if frame.crs is None:
                raise ValueError(f"Source CRS is undefined: {source_path}")

            missing = [
                field for field in self.REQUIRED_FIELDS if field not in frame.columns
            ]

            if missing:
                raise ValueError(f"Missing required fields in {source_path}: {missing}")

            frame["KODE_UNSUR"] = frame["KODE_UNSUR"].astype("string").str.strip()

            frame = frame[
                frame["KODE_UNSUR"].isin(list(self.analysis_categories))
            ].copy()

            if frame.empty:
                self.logger.warning(
                    "No selected categories found in %s.",
                    source_key,
                )
                continue

            invalid = (
                frame.geometry.isna()
                | frame.geometry.is_empty
                | ~frame.geometry.is_valid
            )

            if invalid.any():
                raise ValueError(f"Invalid geometries found in source: {source_key}")

            frame["SOURCE_KEY"] = source_key
            frames.append(frame)

        if not frames:
            raise ValueError("No water features found for selected categories.")

        return frames

    def _prepare_features(
        self,
        frames: list[gpd.GeoDataFrame],
        grid_geometry: Any,
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        """Combine sources and prepare vector data for rasterization."""

        import pandas as pd

        combined = gpd.GeoDataFrame(
            pd.concat(frames, ignore_index=True),
            geometry="geometry",
            crs=frames[0].crs,
        )

        combined = combined.to_crs("EPSG:4326")

        vector_frames = combined.copy()

        analysis = combined.to_crs(self.analysis_crs)

        intersects_grid = analysis.geometry.intersects(grid_geometry)
        analysis = analysis.loc[intersects_grid].copy()

        if analysis.empty:
            raise ValueError(
                "Selected water features do not intersect the common grid."
            )

        return vector_frames, analysis

    def _validate_grid(self, raster_path: Path) -> dict[str, Any]:
        """Validate raster against the project common grid."""

        expected_transform = Affine(*self.grid["transform"])
        expected_bounds = self.grid["bounds"]
        expected_resolution = float(self.grid["resolution"])

        with rasterio.open(raster_path) as src:
            if src.count != 1:
                raise ValueError("Distance raster must contain one band.")

            if src.crs is None or src.crs.to_string() != self.analysis_crs:
                raise ValueError("Distance raster CRS mismatch.")

            if src.width != self.grid["width"] or src.height != self.grid["height"]:
                raise ValueError("Distance raster dimensions mismatch.")

            if not math.isclose(
                src.res[0], expected_resolution, abs_tol=1e-7
            ) or not math.isclose(src.res[1], expected_resolution, abs_tol=1e-7):
                raise ValueError("Distance raster resolution mismatch.")

            if not src.transform.almost_equals(expected_transform, precision=1e-7):
                raise ValueError("Distance raster transform mismatch.")

            actual_bounds = (
                src.bounds.left,
                src.bounds.bottom,
                src.bounds.right,
                src.bounds.top,
            )

            if any(
                not math.isclose(actual, expected, abs_tol=1e-6)
                for actual, expected in zip(actual_bounds, expected_bounds, strict=True)
            ):
                raise ValueError("Distance raster extent mismatch.")

            if src.nodata is None or not math.isclose(
                src.nodata, self.nodata, abs_tol=1e-7
            ):
                raise ValueError("Distance raster NoData mismatch.")

            return {
                "crs": src.crs.to_string(),
                "resolution": list(src.res),
                "width": src.width,
                "height": src.height,
                "nodata": src.nodata,
                "bounds": list(actual_bounds),
                "transform": list(src.transform)[:6],
            }

    def _generate_distance_raster(
        self,
        features: gpd.GeoDataFrame,
        aoi_geometry: Any,
        output_path: Path,
    ) -> dict[str, Any]:
        """Rasterize water lines and calculate Euclidean distance."""

        width = int(self.grid["width"])
        height = int(self.grid["height"])
        transform = Affine(*self.grid["transform"])
        resolution = float(self.grid["resolution"])

        grid_bounds = self.grid["bounds"]
        grid_geometry = box(*grid_bounds)

        geometries = [
            (geometry, 1)
            for geometry in features.geometry
            if geometry is not None
            and not geometry.is_empty
            and geometry.intersects(grid_geometry)
        ]

        if not geometries:
            raise ValueError("No water geometries intersect the common grid.")

        self.logger.info("Rasterizing %s selected water features.", len(geometries))

        water_mask_array = rasterize(
            geometries,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype=np.uint8,
            all_touched=False,
        )

        water_mask = np.asarray(water_mask_array, dtype=bool)

        water_pixels = int(np.count_nonzero(water_mask))

        if water_pixels == 0:
            raise ValueError("Water rasterization produced no valid pixels.")

        self.logger.info("Calculating Euclidean distance transform.")

        distance_array = distance_transform_edt(
            ~water_mask,
            sampling=(resolution, resolution),
        )

        distances = np.asarray(distance_array, dtype=np.float32)

        aoi_mask_array = rasterize(
            [(aoi_geometry, 1)],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype=np.uint8,
            all_touched=False,
        )

        aoi_mask = np.asarray(aoi_mask_array, dtype=bool)

        aoi_pixels = int(np.count_nonzero(aoi_mask))

        if aoi_pixels == 0:
            raise ValueError("AOI does not overlap the common grid.")

        distances[~aoi_mask] = self.nodata

        profile = {
            "driver": "GTiff",
            "width": width,
            "height": height,
            "count": 1,
            "dtype": self.OUTPUT_DTYPE,
            "crs": self.analysis_crs,
            "transform": transform,
            "nodata": self.nodata,
            "compress": self.COMPRESSION,
            "predictor": self.PREDICTOR,
            "tiled": True,
            "BIGTIFF": "IF_SAFER",
        }

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(distances, 1)

        valid_distances = distances[aoi_mask]

        return {
            "selected_feature_count": len(features),
            "water_pixels": water_pixels,
            "aoi_pixels": aoi_pixels,
            "valid_pixels": int(valid_distances.size),
            "minimum_distance_m": float(np.min(valid_distances)),
            "maximum_distance_m": float(np.max(valid_distances)),
            "mean_distance_m": float(
                np.divide(
                    np.sum(valid_distances, dtype=np.float64),
                    valid_distances.size,
                )
            ),
            "median_distance_m": float(np.median(valid_distances)),
            "distance_method": (
                "Euclidean distance transform on a 10 m rasterized "
                "water network; distances are measured between pixel centers."
            ),
        }

    def run(self) -> dict[str, Any]:
        """Process water features and generate distance-to-water predictor."""

        output_dir = self.paths.create("processed_water")
        raster_dir = self.paths.get("predictors") / self.OUTPUT_DIRECTORY
        raster_dir.mkdir(parents=True, exist_ok=True)

        vector_path = output_dir / self.VECTOR_FILENAME
        raster_path = raster_dir / self.RASTER_FILENAME
        report_path = output_dir / self.REPORT_FILENAME

        temporary_vector = vector_path.with_name(f".{vector_path.stem}.tmp.geojson")
        temporary_raster = raster_path.with_name(f".{raster_path.stem}.tmp.tif")
        temporary_report = report_path.with_name(f".{report_path.name}.tmp")

        try:
            self.logger.info("Starting water feature processing.")

            aoi_geometry = self._load_aoi()
            frames = self._load_source_frames()

            grid_geometry = box(*self.grid["bounds"])

            vector_features, analysis_features = self._prepare_features(
                frames,
                grid_geometry,
            )

            vector_features.to_file(
                temporary_vector,
                driver="GeoJSON",
            )

            statistics = self._generate_distance_raster(
                analysis_features,
                aoi_geometry,
                temporary_raster,
            )

            grid_validation = self._validate_grid(temporary_raster)

            report = {
                "status": "SUCCESS",
                "analysis_crs": self.analysis_crs,
                "categories": sorted(self.analysis_categories),
                "source_feature_count": sum(len(frame) for frame in frames),
                "selected_feature_count": len(analysis_features),
                "vector_output": str(vector_path),
                "raster_output": str(raster_path),
                "grid": grid_validation,
                "statistics": statistics,
            }

            with temporary_report.open("w", encoding="utf-8") as file:
                json.dump(report, file, indent=4)

            temporary_vector.replace(vector_path)
            temporary_raster.replace(raster_path)
            temporary_report.replace(report_path)

            self.logger.info("Water feature processing completed successfully.")

            return {
                "status": "SUCCESS",
                "vector": str(vector_path),
                "raster": str(raster_path),
                "report": str(report_path),
                "selected_feature_count": len(analysis_features),
            }

        except Exception:
            self.logger.exception("Water feature processing failed.")
            raise

        finally:
            for path in (
                temporary_vector,
                temporary_raster,
                temporary_report,
            ):
                if path.exists():
                    path.unlink()
