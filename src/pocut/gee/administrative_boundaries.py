"""Acquire administrative boundaries from FAO GAUL 2025 Level 2."""

import json
from pathlib import Path
from typing import Any, ClassVar

from pocut.core.config import ProjectConfig
from pocut.gee.gee_initializer import GEEInitializer


class AdministrativeBoundaryAcquisition:
    """Acquire and save selected administrative boundaries from Earth Engine."""

    DATASET_ID: ClassVar[str] = "FAO/GAUL/2025/level2"
    FILTER_PROPERTY: ClassVar[str] = "DISP_EN"

    REGIONS: ClassVar[dict[str, str]] = {
        "aceh_utara": "Aceh Utara, Aceh, Indonesia",
        "bener_meriah": "Bener Meriah, Aceh, Indonesia",
    }

    DEFAULT_OUTPUT_DIR: ClassVar[Path] = Path("data/raw/boundaries")

    def __init__(
        self,
        config: ProjectConfig,
        gee_initializer: GEEInitializer,
        output_dir: Path | str | None = None,
    ) -> None:
        self.config = config
        self.gee_initializer = gee_initializer

        self.output_dir = (
            config.resolve_path(output_dir)
            if output_dir is not None
            else config.resolve_path(self.DEFAULT_OUTPUT_DIR)
        )

        self._ee: Any | None = None
        self._collection: Any | None = None

    def _get_collection(self) -> Any:
        """Initialize Earth Engine and retrieve the GAUL collection."""
        if self._collection is not None:
            return self._collection

        ee = self.gee_initializer.initialize()

        self._ee = ee
        self._collection = ee.FeatureCollection(self.DATASET_ID)

        return self._collection

    def fetch_boundary(self, region_name: str) -> dict[str, Any]:
        """Fetch one administrative boundary as a GeoJSON feature."""
        if region_name not in self.REGIONS:
            raise ValueError(
                f"Unsupported region: {region_name}. "
                f"Available regions: {list(self.REGIONS)}"
            )

        collection = self._get_collection()
        ee = self._ee

        if ee is None:
            raise RuntimeError("Earth Engine initialization failed.")

        selected = collection.filter(
            ee.Filter.eq(
                self.FILTER_PROPERTY,
                self.REGIONS[region_name],
            )
        )

        feature_count = selected.size().getInfo()

        if feature_count != 1:
            raise RuntimeError(
                f"Expected exactly one feature for {region_name}, "
                f"but found {feature_count}."
            )

        feature = selected.first().getInfo()

        if not isinstance(feature, dict):
            raise TypeError(f"Invalid Earth Engine response for {region_name}.")

        if feature.get("type") != "Feature":
            raise ValueError(
                f"Earth Engine response for {region_name} is not a GeoJSON Feature."
            )

        if not feature.get("geometry"):
            raise ValueError(f"Geometry is missing for {region_name}.")

        return feature

    def save_geojson(
        self,
        region_name: str,
        feature: dict[str, Any],
    ) -> Path:
        """Save an administrative boundary as a GeoJSON file."""
        if region_name not in self.REGIONS:
            raise ValueError(f"Unsupported region: {region_name}")

        if feature.get("type") != "Feature" or not feature.get("geometry"):
            raise ValueError("Cannot save an invalid GeoJSON feature.")

        geojson = {
            "type": "FeatureCollection",
            "features": [feature],
        }

        self.output_dir.mkdir(parents=True, exist_ok=True)

        output_path = self.output_dir / f"{region_name}.geojson"
        temporary_path = output_path.with_suffix(".geojson.tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                geojson,
                file,
                ensure_ascii=False,
                indent=2,
            )

        temporary_path.replace(output_path)

        return output_path

    def run(self) -> dict[str, Path]:
        """Acquire and save all configured administrative boundaries."""
        output_paths: dict[str, Path] = {}

        for region_name in self.REGIONS:
            feature = self.fetch_boundary(region_name)
            output_path = self.save_geojson(region_name, feature)
            output_paths[region_name] = output_path

        return output_paths
