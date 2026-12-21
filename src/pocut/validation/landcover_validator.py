import json
from math import isclose
from typing import Any, ClassVar

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.core.spatial import SpatialConfig
from pocut.validation.raster_validator import RasterValidator
from pocut.validation.spatial_validator import ValidationResult


class LandCoverValidator:
    """Validate categorical land-cover raster data for Pocut."""

    RASTER_FILENAME: ClassVar[str] = "landcover_esri_2025.tif"
    AOI_FILENAME: ClassVar[str] = "aoi_focus.geojson"
    GRID_FILENAME: ClassVar[str] = "common_grid.json"
    REPORT_FILENAME: ClassVar[str] = "landcover_validation.json"

    CLASS_NAMES: ClassVar[dict[int, str]] = {
        1: "Water",
        2: "Trees",
        4: "Flooded vegetation",
        5: "Crops",
        7: "Built area",
        8: "Bare ground",
        9: "Snow/ice",
        11: "Rangeland",
    }

    CLOUD_CLASS: ClassVar[int] = 10
    VALUE_TOLERANCE: ClassVar[float] = 1e-6
    GRID_TOLERANCE: ClassVar[float] = 1e-6

    def __init__(
        self,
        config: ProjectConfig | None = None,
        spatial_config: SpatialConfig | None = None,
    ) -> None:
        self.config = config or ProjectConfig.load()
        self.paths = PathManager(self.config)
        self.raster_validator = RasterValidator(spatial_config)

        self.raster_path = (
            self.paths.get("predictors") / "landcover" / self.RASTER_FILENAME
        )
        self.aoi_path = self.paths.get("processed") / "aoi" / self.AOI_FILENAME
        self.grid_path = self.paths.get("processed") / "alignment" / self.GRID_FILENAME
        self.report_path = (
            self.paths.get("interim") / "landcover" / self.REPORT_FILENAME
        )

    def validate(self) -> ValidationResult:
        """Validate raster metadata, common grid, classes, and AOI coverage."""

        result = ValidationResult()

        metadata, metadata_result = self.raster_validator.inspect(self.raster_path)

        result.errors.extend(metadata_result.errors)
        result.warnings.extend(metadata_result.warnings)

        if metadata is None:
            self._save_report(result)
            return result

        result.details["raster_metadata"] = metadata_result.details.get("metadata", {})

        self._validate_metadata(metadata, result)

        grid = self._load_grid(result)

        if grid is None:
            self._save_report(result)
            return result

        self._validate_grid(metadata, grid, result)

        aoi = self._load_aoi(result)

        if aoi is None:
            self._save_report(result)
            return result

        self._validate_values(aoi, result)

        self._save_report(result)

        return result

    def _validate_metadata(
        self,
        metadata: Any,
        result: ValidationResult,
    ) -> None:
        """Validate land-cover raster metadata requirements."""

        if metadata.band_count != 1:
            result.add_error(f"Expected one raster band, found {metadata.band_count}.")

        if metadata.crs != self.raster_validator.config.crs:
            result.add_error(
                f"Expected CRS {self.raster_validator.config.crs}, "
                f"found {metadata.crs}."
            )

        if not all(
            isclose(
                value,
                10.0,
                rel_tol=0.0,
                abs_tol=self.GRID_TOLERANCE,
            )
            for value in metadata.resolution
        ):
            result.add_error(f"Expected 10 m resolution, found {metadata.resolution}.")

        expected_nodata = self.raster_validator.config.nodata

        if metadata.nodata is None:
            result.add_error("Land-cover raster has no NoData value.")
        elif not isclose(
            metadata.nodata,
            expected_nodata,
            rel_tol=0.0,
            abs_tol=self.VALUE_TOLERANCE,
        ):
            result.add_error(
                f"Expected NoData {expected_nodata}, found {metadata.nodata}."
            )

        if metadata.band_count == 1:
            result.details["data_type"] = metadata.dtypes[0]

    def _load_grid(
        self,
        result: ValidationResult,
    ) -> dict[str, Any] | None:
        """Load the project common-grid specification."""

        if not self.grid_path.is_file():
            result.add_error(f"Common grid specification not found: {self.grid_path}")
            return None

        try:
            with self.grid_path.open(encoding="utf-8") as file:
                grid = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            result.add_error(f"Unable to read common grid: {exc}")
            return None

        required_keys = {
            "crs",
            "resolution",
            "width",
            "height",
            "transform",
            "bounds",
            "nodata",
        }

        missing_keys = required_keys - grid.keys()

        if missing_keys:
            result.add_error(
                "Common grid is missing required fields: "
                f"{', '.join(sorted(missing_keys))}."
            )
            return None

        return grid

    def _validate_grid(
        self,
        metadata: Any,
        grid: dict[str, Any],
        result: ValidationResult,
    ) -> None:
        """Compare raster spatial properties against the common grid."""

        if metadata.crs != grid["crs"]:
            result.add_error("Land-cover CRS differs from common grid CRS.")

        if (metadata.width, metadata.height) != (
            grid["width"],
            grid["height"],
        ):
            result.add_error(
                "Land-cover dimensions differ from common grid dimensions."
            )

        expected_resolution = float(grid["resolution"])

        if any(
            not isclose(
                value,
                expected_resolution,
                rel_tol=0.0,
                abs_tol=self.GRID_TOLERANCE,
            )
            for value in metadata.resolution
        ):
            result.add_error(
                "Land-cover resolution differs from common grid resolution."
            )

        raster_transform = metadata.transform[:6]
        expected_transform = tuple(float(v) for v in grid["transform"][:6])

        if len(raster_transform) != len(expected_transform) or any(
            not isclose(
                actual,
                expected,
                rel_tol=0.0,
                abs_tol=self.GRID_TOLERANCE,
            )
            for actual, expected in zip(
                raster_transform,
                expected_transform,
                strict=True,
            )
        ):
            result.add_error("Land-cover affine transform differs from common grid.")

        if any(
            not isclose(
                actual,
                float(expected),
                rel_tol=0.0,
                abs_tol=self.GRID_TOLERANCE,
            )
            for actual, expected in zip(
                metadata.bounds,
                grid["bounds"],
                strict=True,
            )
        ):
            result.add_error("Land-cover bounds differ from common grid bounds.")

        if metadata.nodata is None or not isclose(
            metadata.nodata,
            float(grid["nodata"]),
            rel_tol=0.0,
            abs_tol=self.VALUE_TOLERANCE,
        ):
            result.add_error("Land-cover NoData differs from common grid NoData.")

        result.details["common_grid"] = {
            "crs": grid["crs"],
            "resolution": grid["resolution"],
            "width": grid["width"],
            "height": grid["height"],
            "bounds": grid["bounds"],
            "nodata": grid["nodata"],
        }

    def _load_aoi(
        self,
        result: ValidationResult,
    ) -> list[Any] | None:
        """Load AOI geometries for raster coverage analysis."""

        if not self.aoi_path.is_file():
            result.add_error(f"AOI file not found: {self.aoi_path}")
            return None

        try:
            gdf = gpd.read_file(self.aoi_path)
        except Exception as exc:
            result.add_error(f"Unable to read AOI: {exc}")
            return None

        if gdf.empty:
            result.add_error("AOI contains no features.")
            return None

        if gdf.crs is None:
            result.add_error("AOI CRS is undefined.")
            return None

        if gdf.geometry.isna().any():
            result.add_error("AOI contains null geometries.")
            return None

        if gdf.geometry.is_empty.any():
            result.add_error("AOI contains empty geometries.")
            return None

        if not gdf.geometry.is_valid.all():
            result.add_error("AOI contains invalid geometries.")
            return None

        try:
            gdf = gdf.to_crs(self.raster_validator.config.crs)
        except Exception as exc:
            result.add_error(f"Unable to reproject AOI: {exc}")
            return None

        geometries = [geometry.__geo_interface__ for geometry in gdf.geometry]

        result.details["aoi"] = {
            "path": str(self.aoi_path),
            "feature_count": len(geometries),
            "crs": self.raster_validator.config.crs,
        }

        return geometries

    def _validate_values(
        self,
        geometries: list[Any],
        result: ValidationResult,
    ) -> None:
        """Validate categorical values and calculate AOI statistics."""

        class_counts = dict.fromkeys(self.CLASS_NAMES, 0)

        total_aoi_pixels = 0
        valid_pixels = 0
        nodata_pixels = 0
        non_finite_pixels = 0
        fractional_pixels = 0
        cloud_pixels = 0
        unknown_counts: dict[str, int] = {}

        with rasterio.open(self.raster_path) as dataset:
            for _, window in dataset.block_windows(1):
                data = dataset.read(1, window=window)

                aoi_mask = geometry_mask(
                    geometries,
                    out_shape=(
                        int(window.height),
                        int(window.width),
                    ),
                    transform=dataset.window_transform(window),
                    invert=True,
                    all_touched=False,
                )

                total_aoi_pixels += int(np.count_nonzero(aoi_mask))

                finite_mask = np.isfinite(data)
                non_finite_pixels += int(np.count_nonzero(aoi_mask & ~finite_mask))

                nodata_mask = data == dataset.nodata

                nodata_pixels += int(np.count_nonzero(aoi_mask & nodata_mask))

                valid_mask = aoi_mask & finite_mask & ~nodata_mask

                valid_data = data[valid_mask]

                valid_pixels += int(valid_data.size)

                if valid_data.size == 0:
                    continue

                rounded = np.rint(valid_data)

                fractional_mask = np.abs(valid_data - rounded) > self.VALUE_TOLERANCE

                fractional_pixels += int(np.count_nonzero(fractional_mask))

                integer_values = rounded[~fractional_mask].astype(np.int64)

                values, counts = np.unique(
                    integer_values,
                    return_counts=True,
                )

                for value, count in zip(values, counts, strict=True):
                    class_code = int(value)
                    pixel_count = int(count)

                    if class_code == self.CLOUD_CLASS:
                        cloud_pixels += pixel_count

                    elif class_code in class_counts:
                        class_counts[class_code] += pixel_count

                    else:
                        key = str(class_code)
                        unknown_counts[key] = unknown_counts.get(key, 0) + pixel_count

        if total_aoi_pixels == 0:
            result.add_error("AOI does not intersect the raster pixel grid.")
            return

        coverage = (valid_pixels / total_aoi_pixels) * 100.0

        nodata_percentage = (nodata_pixels / total_aoi_pixels) * 100.0

        result.details["aoi_statistics"] = {
            "total_pixels": total_aoi_pixels,
            "valid_pixels": valid_pixels,
            "nodata_pixels": nodata_pixels,
            "non_finite_pixels": non_finite_pixels,
            "coverage_percentage": round(coverage, 4),
            "nodata_percentage": round(nodata_percentage, 4),
        }

        if non_finite_pixels > 0:
            result.add_error(f"Found {non_finite_pixels} non-finite pixels inside AOI.")

        if fractional_pixels > 0:
            result.add_error(
                f"Found {fractional_pixels} non-integer categorical pixels."
            )

        if cloud_pixels > 0:
            result.add_error(
                f"Cloud class {self.CLOUD_CLASS} remains in "
                f"{cloud_pixels} valid AOI pixels."
            )

        if unknown_counts:
            result.add_error(f"Unknown land-cover classes found: {unknown_counts}.")

        if valid_pixels == 0:
            result.add_error("No valid land-cover pixels found inside AOI.")

        class_total = sum(class_counts.values())

        if class_total != valid_pixels:
            result.add_error(
                "Categorical class counts do not match valid pixel count. "
                f"Class total: {class_total}; valid pixels: {valid_pixels}."
            )

        class_distribution = {}

        for class_code, class_name in self.CLASS_NAMES.items():
            count = class_counts[class_code]

            percentage = (count / valid_pixels) * 100.0 if valid_pixels > 0 else 0.0

            class_distribution[str(class_code)] = {
                "name": class_name,
                "pixel_count": count,
                "percentage": round(percentage, 4),
            }

        result.details["class_distribution"] = class_distribution
        result.details["unknown_classes"] = unknown_counts
        result.details["cloud_pixels"] = cloud_pixels
        result.details["fractional_pixels"] = fractional_pixels

    def _save_report(
        self,
        result: ValidationResult,
    ) -> None:
        """Save validation results as JSON."""

        self.report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = {
            "status": "PASS" if result.is_valid else "FAIL",
            "is_valid": result.is_valid,
            "errors": result.errors,
            "warnings": result.warnings,
            "details": result.details,
        }

        temporary_path = self.report_path.with_suffix(".tmp")

        try:
            with temporary_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    report,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                )

            temporary_path.replace(self.report_path)

        except (OSError, TypeError, ValueError) as exc:
            result.add_error(f"Unable to save land-cover validation report: {exc}")

            if temporary_path.exists():
                temporary_path.unlink()
