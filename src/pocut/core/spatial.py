from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class SpatialConfig:
    """Shared spatial settings for Pocut analysis."""

    DEFAULT_CRS: ClassVar[str] = "EPSG:32647"
    DEFAULT_NODATA: ClassVar[float] = -9999.0

    crs: str = DEFAULT_CRS
    resolution: float | None = None
    nodata: float = DEFAULT_NODATA

    def __post_init__(self) -> None:
        if self.crs != self.DEFAULT_CRS:
            raise ValueError(f"Unsupported working CRS: {self.crs}")

        if self.resolution is not None and self.resolution <= 0:
            raise ValueError("Raster resolution must be positive or null.")

    @classmethod
    def from_project_config(
        cls,
        config: dict,
    ) -> "SpatialConfig":
        return cls(
            crs=config["crs"],
            resolution=config.get("resolution"),
            nodata=float(config["nodata"]),
        )
