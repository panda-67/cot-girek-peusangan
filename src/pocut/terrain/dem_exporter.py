"""DEM export workflow."""

import json
import re
from pathlib import Path
from typing import Any, ClassVar

import geopandas as gpd

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.raster.gee_exporter import GEEExporter


class DEMExporter:
    """Export the configured primary DEM using the common analysis grid."""

    AOI_RELATIVE_PATH: ClassVar[Path] = Path(
        "aoi",
        "aoi_focus.geojson",
    )

    METADATA_FILENAME: ClassVar[str] = "dem_export.json"
    EXPORT_PREFIX: ClassVar[str] = "POCUT"

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.exporter = GEEExporter(config)
        self.ee = self.exporter.ee

    def _get_source_config(self) -> dict[str, Any]:
        """Get and validate the configured primary DEM source."""

        source = self.config.dem["primary"]

        required_keys = ("name", "provider", "asset_id", "band")

        missing = [key for key in required_keys if key not in source]

        if missing:
            raise ValueError(f"Primary DEM configuration is missing keys: {missing}")

        for key in required_keys:
            value = source[key]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid primary DEM configuration: {key}")

        return source

    @staticmethod
    def _create_source_identifier(name: str) -> str:
        """Convert a DEM source name into a filename-safe identifier."""

        identifier = (
            re.sub(
                r"[^A-Za-z0-9]+",
                "_",
                name.strip(),
            )
            .strip("_")
            .upper()
        )

        if not identifier:
            raise ValueError("DEM source name cannot produce a valid identifier.")

        return identifier

    def _load_roi(self) -> Any:
        """Load the primary AOI and convert it to EE geometry."""

        aoi_path = self.paths.get("processed") / self.AOI_RELATIVE_PATH

        if not aoi_path.is_file():
            raise FileNotFoundError(f"Primary AOI not found: {aoi_path}")

        aoi = gpd.read_file(aoi_path)

        if aoi.empty or len(aoi) != 1:
            raise ValueError("Primary AOI must contain exactly one feature.")

        if aoi.crs is None:
            raise ValueError("Primary AOI has no CRS.")

        aoi = aoi.to_crs("EPSG:4326")
        geometry = aoi.geometry.iloc[0]

        if geometry is None or geometry.is_empty:
            raise ValueError("Primary AOI geometry is empty.")

        if not geometry.is_valid:
            raise ValueError("Primary AOI geometry is invalid.")

        return self.ee.Geometry(geometry.__geo_interface__)

    def _load_dem(self, source: dict[str, Any]) -> Any:
        """Load the configured DEM image and select its band."""

        return self.ee.Image(source["asset_id"]).select(source["band"])

    def _save_metadata(
        self,
        metadata: dict[str, Any],
    ) -> Path:
        """Persist export metadata for the download workflow."""

        metadata_path = self.paths.create("interim") / self.METADATA_FILENAME

        temporary_path = metadata_path.with_suffix(".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False,
            )

        temporary_path.replace(metadata_path)

        return metadata_path

    def run(self) -> dict[str, Any]:
        """Submit the configured primary DEM export."""

        source = self._get_source_config()
        source_identifier = self._create_source_identifier(source["name"])

        filename = f"{self.EXPORT_PREFIX}_{source_identifier}"

        roi = self._load_roi()
        dem = self._load_dem(source)

        export_result = self.exporter.export(
            image=dem,
            description=filename,
            filename=filename,
            roi=roi,
        )

        metadata = {
            **export_result,
            "source": {
                "name": source["name"],
                "provider": source["provider"],
                "asset_id": source["asset_id"],
                "band": source["band"],
                "role": "primary",
            },
        }

        metadata_path = self._save_metadata(metadata)
        metadata["metadata_path"] = str(metadata_path)

        return metadata
