from dataclasses import dataclass, field
from math import isfinite
from typing import Any, ClassVar

from pyproj import CRS
from pyproj.exceptions import CRSError

from pocut.core.spatial import SpatialConfig


@dataclass
class ValidationResult:
    """Store the result of a spatial validation operation."""

    is_valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        self.is_valid = False

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


class SpatialValidator:
    """Validate general spatial metadata against Pocut standards."""

    DEFAULT_CONFIG: ClassVar[SpatialConfig] = SpatialConfig()

    def __init__(
        self,
        spatial_config: SpatialConfig | None = None,
    ) -> None:
        self.config = spatial_config or self.DEFAULT_CONFIG

    def validate_crs(
        self,
        source_crs: str | CRS | int | None,
    ) -> ValidationResult:
        """Validate CRS definition and compare it with the working CRS."""
        result = ValidationResult()

        if source_crs is None:
            result.add_error("Source CRS is undefined.")
            return result

        try:
            parsed_crs = CRS.from_user_input(source_crs)
            expected_crs = CRS.from_user_input(self.config.crs)
        except (CRSError, ValueError, TypeError) as exc:
            result.add_error(f"Invalid CRS definition: {exc}")
            return result

        result.details["source_crs"] = parsed_crs.to_string()
        result.details["working_crs"] = expected_crs.to_string()

        if parsed_crs != expected_crs:
            result.add_warning(
                f"Source CRS ({parsed_crs.to_string()}) differs from "
                f"working CRS ({expected_crs.to_string()}). "
                "Reprojection may be required during preprocessing."
            )
            result.details["matches_working_crs"] = False
        else:
            result.details["matches_working_crs"] = True

        return result

    def validate_bounds(
        self,
        bounds: tuple[float, float, float, float] | None,
    ) -> ValidationResult:
        """Validate spatial bounds in xmin, ymin, xmax, ymax order."""
        result = ValidationResult()

        if bounds is None:
            result.add_error("Spatial bounds are undefined.")
            return result

        if len(bounds) != 4:
            result.add_error("Bounds must contain exactly four values.")
            return result

        try:
            xmin, ymin, xmax, ymax = (float(value) for value in bounds)
        except (TypeError, ValueError) as exc:
            result.add_error(f"Invalid bounds values: {exc}")
            return result

        if not all(isfinite(value) for value in (xmin, ymin, xmax, ymax)):
            result.add_error("Bounds contain non-finite values.")
            return result

        if xmin >= xmax or ymin >= ymax:
            result.add_error(
                "Invalid bounds: minimum coordinates must be smaller "
                "than maximum coordinates."
            )
            return result

        result.details["bounds"] = (xmin, ymin, xmax, ymax)
        return result

    def validate_resolution(
        self,
        resolution: float | tuple[float, float] | None,
    ) -> ValidationResult:
        """Validate raster resolution without imposing an unselected grid size."""
        result = ValidationResult()

        if resolution is None:
            result.add_warning("Raster resolution has not been established for Pocut.")
            return result

        if isinstance(resolution, (int, float)):
            values = (float(resolution),)
        else:
            try:
                values = tuple(float(value) for value in resolution)
            except (TypeError, ValueError) as exc:
                result.add_error(f"Invalid resolution values: {exc}")
                return result

        if len(values) not in (1, 2):
            result.add_error("Resolution must be a scalar or a pair of values.")
            return result

        if not all(isfinite(value) and value > 0 for value in values):
            result.add_error("Resolution values must be finite and greater than zero.")
            return result

        result.details["resolution"] = values
        return result
