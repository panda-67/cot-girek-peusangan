"""DEM download workflow."""

import json
from typing import Any, ClassVar

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.raster.raster_downloader import RasterDownloader


class DEMDownloader:
    """Download and validate the configured DEM export."""

    METADATA_FILENAME: ClassVar[str] = "dem_export.json"

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.downloader = RasterDownloader(config)

    def _load_metadata(self) -> dict[str, Any]:
        """Load persisted Earth Engine export metadata."""

        metadata_path = self.paths.get("interim") / self.METADATA_FILENAME

        if not metadata_path.is_file():
            raise FileNotFoundError(f"DEM export metadata not found: {metadata_path}")

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        required_keys = (
            "task_id",
            "filename",
            "drive_folder",
            "state",
            "source",
        )

        missing = [key for key in required_keys if key not in metadata]

        if missing:
            raise ValueError(f"DEM export metadata is missing keys: {missing}")

        for key in ("task_id", "filename", "drive_folder"):
            value = metadata[key]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid DEM export metadata: {key}")

        if metadata["state"] in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"DEM export task failed: {metadata['state']}")

        source = metadata["source"]

        if not isinstance(source, dict):
            raise ValueError("Invalid DEM source metadata.")

        if not source.get("name") or not source.get("asset_id"):
            raise ValueError("DEM source metadata is incomplete.")

        return metadata

    def run(self) -> dict[str, Any]:
        """Download and validate the exported DEM."""

        metadata = self._load_metadata()

        output_directory = self.paths.create("raw_dem")

        output_path = output_directory / f"{metadata['filename']}.tif"

        result = self.downloader.download(
            task_id=metadata["task_id"],
            filename=metadata["filename"],
            output_path=output_path,
            drive_folder=metadata["drive_folder"],
        )

        result["source"] = metadata["source"]

        return result
