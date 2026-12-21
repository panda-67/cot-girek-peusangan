import json
from pathlib import Path
from typing import Any, ClassVar

import geopandas as gpd

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.raster.gee_exporter import GEEExporter


class LandCoverExporter:
    METADATA_FILENAME: ClassVar[str] = "landcover_export.json"
    METADATA_DIRECTORY: ClassVar[str] = "landcover"
    AOI_FILENAME: ClassVar[str] = "aoi_focus.geojson"
    AOI_DIRECTORY: ClassVar[str] = "aoi"
    DRIVE_FOLDER: ClassVar[str] = "POCUT"
    DESCRIPTION_PREFIX: ClassVar[str] = "POCUT_LANDCOVER_ESRI"

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.exporter = GEEExporter(config)
        self.ee = self.exporter.ee

    def _load_aoi(self) -> Any:
        """Load the primary AOI and convert it to Earth Engine geometry."""
        aoi_path = self.paths.get("processed") / self.AOI_DIRECTORY / self.AOI_FILENAME

        if not aoi_path.exists():
            raise FileNotFoundError(f"AOI file not found: {aoi_path}")

        aoi_gdf = gpd.read_file(aoi_path)

        if aoi_gdf.empty:
            raise ValueError("AOI dataset is empty.")

        if aoi_gdf.crs is None:
            raise ValueError("AOI CRS is undefined.")

        aoi_gdf = aoi_gdf.to_crs("EPSG:4326")

        geometry = aoi_gdf.geometry.union_all()

        if geometry.is_empty or not geometry.is_valid:
            raise ValueError("AOI geometry is empty or invalid.")

        return self.ee.Geometry(geometry.__geo_interface__)

    def _load_landcover_image(self) -> tuple[Any, dict[str, Any]]:
        """Load the single annual land-cover image and mask cloud pixels."""
        landcover_config = self.config.landcover

        asset_id = landcover_config["asset_id"]
        year = int(landcover_config["year"])
        band_name = landcover_config["band"]
        cloud_class = int(landcover_config["cloud_class"])

        if not band_name:
            raise ValueError(
                "Land-cover band is not configured. Set landcover.band to 'b1'."
            )

        collection = (
            self.ee.ImageCollection(asset_id)
            .filterDate(
                f"{year}-01-01",
                f"{year + 1}-01-01",
            )
            .filterBounds(self.aoi)
        )

        image_count = collection.size().getInfo()

        if image_count != 1:
            raise ValueError(
                f"Expected exactly one annual land-cover image, found {image_count}."
            )

        image = self.ee.Image(collection.first()).select(band_name)

        # Mask clouds while preserving original class codes.
        image = image.updateMask(image.neq(cloud_class))

        metadata = {
            "asset_id": asset_id,
            "year": year,
            "band": band_name,
            "image_count": image_count,
            "cloud_class": cloud_class,
            "selection_strategy": "single_image",
        }

        return image, metadata

    def _save_metadata(self, metadata: dict[str, Any]) -> Path:
        """Save export metadata atomically."""
        metadata_directory = self.paths.get("interim") / self.METADATA_DIRECTORY
        metadata_directory.mkdir(parents=True, exist_ok=True)

        metadata_path = metadata_directory / self.METADATA_FILENAME
        temporary_path = metadata_path.with_suffix(".tmp")

        try:
            temporary_path.write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(metadata_path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

        return metadata_path

    def export(self) -> dict[str, Any]:
        """Export annual land cover to the Pocut common grid."""
        self.aoi = self._load_aoi()

        image, source_metadata = self._load_landcover_image()

        output_name = self.config.landcover["output_name"]
        filename = Path(output_name).stem

        description = f"{self.DESCRIPTION_PREFIX}_{source_metadata['year']}"

        export_result = self.exporter.export(
            image=image,
            description=description,
            filename=filename,
            roi=self.aoi,
            drive_folder=self.DRIVE_FOLDER,
        )

        metadata = {
            "task_id": export_result["task_id"],
            "filename": filename,
            "output_name": output_name,
            "drive_folder": export_result["drive_folder"],
            "state": export_result["state"],
            "source": source_metadata,
            "export_grid": export_result["grid"],
        }

        metadata_path = self._save_metadata(metadata)

        return {
            "status": "SUBMITTED",
            "metadata_path": str(metadata_path),
            "export": metadata,
        }
