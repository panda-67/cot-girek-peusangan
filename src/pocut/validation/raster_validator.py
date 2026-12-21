from dataclasses import asdict, dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import ClassVar

import rasterio
import rasterio.errors
from pyproj import CRS

from pocut.core.spatial import SpatialConfig
from pocut.validation.spatial_validator import (
    SpatialValidator,
    ValidationResult,
)


@dataclass(frozen=True)
class RasterMetadata:
    """Store metadata extracted from a raster dataset."""

    path: str
    crs: str | None
    width: int
    height: int
    band_count: int
    resolution: tuple[float, float]
    transform: tuple[float, ...]
    bounds: tuple[float, float, float, float]
    nodata: float | None
    dtypes: tuple[str, ...]


class RasterValidator:
    """Inspect and validate raster datasets against Pocut standards."""

    DEFAULT_CONFIG: ClassVar[SpatialConfig] = SpatialConfig()
    TRANSFORM_TOLERANCE: ClassVar[float] = 1e-9
    BOUNDS_TOLERANCE: ClassVar[float] = 1e-6

    def __init__(
        self,
        spatial_config: SpatialConfig | None = None,
    ) -> None:
        self.config = spatial_config or self.DEFAULT_CONFIG
        self.spatial_validator = SpatialValidator(self.config)

    def inspect(
        self,
        raster_path: str | Path,
    ) -> tuple[RasterMetadata | None, ValidationResult]:
        """Read raster metadata without modifying the source dataset."""
        path = Path(raster_path).expanduser().resolve()
        result = ValidationResult()

        if not path.is_file():
            result.add_error(f"Raster file not found: {path}")
            return None, result

        try:
            with rasterio.open(path) as dataset:
                resolution = dataset.res

                if len(resolution) != 2:
                    raise ValueError(
                        "Raster resolution must contain exactly two values."
                    )

                validated_resolution: tuple[float, float] = (
                    float(resolution[0]),
                    float(resolution[1]),
                )

                metadata = RasterMetadata(
                    path=str(path),
                    crs=dataset.crs.to_string() if dataset.crs else None,
                    width=dataset.width,
                    height=dataset.height,
                    band_count=dataset.count,
                    resolution=validated_resolution,
                    transform=tuple(float(value) for value in dataset.transform),
                    bounds=(
                        float(dataset.bounds.left),
                        float(dataset.bounds.bottom),
                        float(dataset.bounds.right),
                        float(dataset.bounds.top),
                    ),
                    nodata=(
                        float(dataset.nodata) if dataset.nodata is not None else None
                    ),
                    dtypes=tuple(dataset.dtypes),
                )

        except (
            rasterio.errors.RasterioError,
            OSError,
            ValueError,
        ) as exc:
            result.add_error(f"Unable to read raster {path}: {exc}")
            return None, result

        result.details["metadata"] = asdict(metadata)

        if metadata.width <= 0 or metadata.height <= 0:
            result.add_error("Raster dimensions must be greater than zero.")

        if metadata.band_count <= 0:
            result.add_error("Raster must contain at least one band.")

        if metadata.crs is None:
            result.add_error("Raster CRS is undefined.")
        else:
            crs_result = self.spatial_validator.validate_crs(metadata.crs)
            result.warnings.extend(crs_result.warnings)
            result.errors.extend(crs_result.errors)

            if not crs_result.is_valid:
                result.is_valid = False

        bounds_result = self.spatial_validator.validate_bounds(metadata.bounds)
        result.errors.extend(bounds_result.errors)

        if not bounds_result.is_valid:
            result.is_valid = False

        if not all(isfinite(value) and value > 0 for value in metadata.resolution):
            result.add_error("Raster resolution must be finite and positive.")

        if metadata.nodata is None:
            result.add_warning("Raster NoData value is not defined.")
        elif not isclose(
            metadata.nodata,
            self.config.nodata,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            result.add_warning(
                f"Raster NoData ({metadata.nodata}) differs from "
                f"Pocut NoData ({self.config.nodata}). "
                "Standardization may be required during preprocessing."
            )

        return metadata, result

    def validate_raster(
        self,
        raster_path: str | Path,
        expected_bands: int | None = None,
    ) -> ValidationResult:
        """Validate raster metadata and optional expected band count."""
        metadata, result = self.inspect(raster_path)

        if metadata is None:
            return result

        if expected_bands is not None:
            if expected_bands <= 0:
                result.add_error("Expected band count must be greater than zero.")
            elif metadata.band_count != expected_bands:
                result.add_error(
                    f"Expected {expected_bands} bands, found {metadata.band_count}."
                )

        return result

    def validate_grid(
        self,
        reference_path: str | Path,
        candidate_path: str | Path,
    ) -> ValidationResult:
        """Compare two rasters for analysis-grid compatibility."""
        reference, reference_result = self.inspect(reference_path)
        candidate, candidate_result = self.inspect(candidate_path)

        result = ValidationResult()
        result.errors.extend(reference_result.errors)
        result.errors.extend(candidate_result.errors)
        result.warnings.extend(reference_result.warnings)
        result.warnings.extend(candidate_result.warnings)

        if reference is None or candidate is None:
            result.is_valid = False
            return result

        result.details["reference"] = reference.path
        result.details["candidate"] = candidate.path

        if reference.crs is None or candidate.crs is None:
            result.add_error("Both rasters must have a defined CRS.")
        elif CRS.from_user_input(reference.crs) != CRS.from_user_input(candidate.crs):
            result.add_error("Raster CRS does not match.")

        if (reference.width, reference.height) != (
            candidate.width,
            candidate.height,
        ):
            result.add_error("Raster dimensions do not match.")

        for index, (ref_value, candidate_value) in enumerate(
            zip(reference.transform, candidate.transform, strict=True),
            start=1,
        ):
            if not isclose(
                ref_value,
                candidate_value,
                rel_tol=0.0,
                abs_tol=self.TRANSFORM_TOLERANCE,
            ):
                result.add_error(
                    f"Raster affine transform differs at coefficient {index}."
                )

        for index, (ref_value, candidate_value) in enumerate(
            zip(reference.bounds, candidate.bounds, strict=True),
            start=1,
        ):
            if not isclose(
                ref_value,
                candidate_value,
                rel_tol=0.0,
                abs_tol=self.BOUNDS_TOLERANCE,
            ):
                result.add_error(f"Raster bounds differ at coordinate {index}.")

        if any(
            not isclose(
                ref_value,
                candidate_value,
                rel_tol=0.0,
                abs_tol=self.TRANSFORM_TOLERANCE,
            )
            for ref_value, candidate_value in zip(
                reference.resolution,
                candidate.resolution,
                strict=True,
            )
        ):
            result.add_error("Raster resolutions do not match.")

        if result.errors:
            result.is_valid = False

        return result
