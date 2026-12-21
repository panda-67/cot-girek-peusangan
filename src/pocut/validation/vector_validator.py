from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import geopandas as gpd
import numpy as np

from pocut.core.spatial import SpatialConfig
from pocut.validation.spatial_validator import (
    SpatialValidator,
    ValidationResult,
)


@dataclass(frozen=True)
class VectorMetadata:
    """Metadata extracted from a vector dataset."""

    path: Path
    crs: str | None
    feature_count: int
    geometry_types: tuple[str, ...]
    bounds: tuple[float, float, float, float] | None
    null_geometry_count: int
    empty_geometry_count: int
    invalid_geometry_count: int


class VectorValidator:
    """Validate vector datasets and their spatial properties."""

    DEFAULT_CONFIG: ClassVar[SpatialConfig] = SpatialConfig()

    def __init__(
        self,
        config: SpatialConfig | None = None,
    ) -> None:
        self.config = config or self.DEFAULT_CONFIG
        self.spatial_validator = SpatialValidator(self.config)

    def inspect(
        self,
        path: Path | str,
    ) -> tuple[VectorMetadata | None, ValidationResult]:
        """Inspect a vector dataset and validate its metadata."""

        vector_path = Path(path).expanduser().resolve()
        result = ValidationResult()

        if not vector_path.is_file():
            result.add_error(f"Vector file does not exist: {vector_path}")
            return None, result

        try:
            gdf = gpd.read_file(vector_path)
        except Exception as exc:
            result.add_error(f"Unable to read vector file: {exc}")
            return None, result

        crs = gdf.crs.to_string() if gdf.crs is not None else None

        geometry = gdf.geometry

        null_mask = geometry.isna()
        empty_mask = geometry.is_empty

        invalid_mask = ~null_mask & ~empty_mask & ~geometry.is_valid

        geometry_types = tuple(
            sorted(
                str(geometry_type)
                for geometry_type in geometry.dropna().geom_type.unique()
            )
        )

        bounds_array = gdf.total_bounds

        bounds: tuple[float, float, float, float] | None = None

        if len(bounds_array) == 4 and np.isfinite(bounds_array).all():
            bounds = (
                float(bounds_array[0]),
                float(bounds_array[1]),
                float(bounds_array[2]),
                float(bounds_array[3]),
            )
        metadata = VectorMetadata(
            path=vector_path,
            crs=crs,
            feature_count=len(gdf),
            geometry_types=geometry_types,
            bounds=bounds,
            null_geometry_count=int(null_mask.sum()),
            empty_geometry_count=int(empty_mask.sum()),
            invalid_geometry_count=int(invalid_mask.sum()),
        )

        self._validate_metadata(metadata, result)

        return metadata, result

    def _validate_metadata(
        self,
        metadata: VectorMetadata,
        result: ValidationResult,
    ) -> None:
        """Validate extracted vector metadata."""

        if metadata.crs is None:
            result.add_error("CRS is undefined.")
        else:
            crs_result = self.spatial_validator.validate_crs(metadata.crs)

            for error in crs_result.errors:
                result.add_error(error)

            for warning in crs_result.warnings:
                result.add_warning(warning)

        if metadata.bounds is None:
            result.add_warning("Vector dataset has no spatial bounds.")
        else:
            xmin, ymin, xmax, ymax = metadata.bounds

            if not np.isfinite(metadata.bounds).all():
                result.add_error("Vector dataset contains non-finite bounds.")

            elif xmin > xmax or ymin > ymax:
                result.add_error("Vector dataset has invalid bounds.")

        if metadata.feature_count == 0:
            result.add_warning("Vector dataset contains no features.")

        if metadata.null_geometry_count > 0:
            result.add_warning(
                f"Found {metadata.null_geometry_count} features with null geometry."
            )

        if metadata.empty_geometry_count > 0:
            result.add_warning(
                f"Found {metadata.empty_geometry_count} features with empty geometry."
            )

        if metadata.invalid_geometry_count > 0:
            result.add_warning(
                f"Found {metadata.invalid_geometry_count} "
                "features with invalid geometry."
            )

        if not metadata.geometry_types:
            result.add_warning("No valid geometry types were identified.")

    def validate_vector(
        self,
        path: Path | str,
        expected_geometry_types: set[str] | None = None,
    ) -> ValidationResult:
        """Validate a vector dataset with optional geometry constraints."""

        metadata, result = self.inspect(path)

        if metadata is None:
            return result

        if expected_geometry_types is not None:
            unexpected_types = set(metadata.geometry_types) - expected_geometry_types

            if unexpected_types:
                result.add_error(
                    "Unexpected geometry types: "
                    f"{', '.join(sorted(unexpected_types))}. "
                    f"Expected: {', '.join(sorted(expected_geometry_types))}."
                )

        return result
