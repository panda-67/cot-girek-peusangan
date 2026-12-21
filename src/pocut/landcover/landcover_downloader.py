"""Land-cover download workflow."""

import json
from pathlib import Path
from typing import Any, ClassVar

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.raster.raster_downloader import RasterDownloader


class LandCoverDownloader:
    """Download and validate the exported annual land-cover raster."""

    METADATA_FILENAME: ClassVar[str] = "landcover_export.json"
    METADATA_DIRECTORY: ClassVar[str] = "landcover"
    OUTPUT_DIRECTORY: ClassVar[str] = "landcover"
    FAILED_STATES: ClassVar[tuple[str, ...]] = (
        "FAILED",
        "CANCELLED",
    )
    REQUIRED_METADATA_KEYS: ClassVar[tuple[str, ...]] = (
        "task_id",
        "filename",
        "output_name",
        "drive_folder",
        "state",
        "source",
        "export_grid",
    )
    REQUIRED_SOURCE_KEYS: ClassVar[tuple[str, ...]] = (
        "asset_id",
        "year",
        "band",
        "image_count",
        "cloud_class",
        "selection_strategy",
    )

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.downloader = RasterDownloader(config)

    def _load_metadata(self) -> dict[str, Any]:
        """Load persisted Earth Engine land-cover export metadata."""

        metadata_path = (
            self.paths.get("interim") / self.METADATA_DIRECTORY / self.METADATA_FILENAME
        )

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Land-cover export metadata not found: {metadata_path}"
            )

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        if not isinstance(metadata, dict):
            raise ValueError("Land-cover export metadata must be a JSON object.")

        missing = [key for key in self.REQUIRED_METADATA_KEYS if key not in metadata]

        if missing:
            raise ValueError(f"Land-cover export metadata is missing keys: {missing}")

        # Validate string metadata.
        for key in (
            "task_id",
            "filename",
            "output_name",
            "drive_folder",
            "state",
        ):
            value = metadata[key]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid land-cover export metadata: {key}")

        # Prevent unexpected output paths.
        output_name = Path(metadata["output_name"])

        if output_name.name != metadata[
            "output_name"
        ] or output_name.suffix.lower() not in (".tif", ".tiff"):
            raise ValueError(
                "Invalid land-cover output filename. "
                "Expected a TIFF filename without directory components."
            )

        if metadata["state"] in self.FAILED_STATES:
            raise RuntimeError(f"Land-cover export task failed: {metadata['state']}")

        # Validate source metadata.
        source = metadata["source"]

        if not isinstance(source, dict):
            raise ValueError("Invalid land-cover source metadata.")

        missing_source = [key for key in self.REQUIRED_SOURCE_KEYS if key not in source]

        if missing_source:
            raise ValueError(
                f"Land-cover source metadata is incomplete: {missing_source}"
            )

        if not isinstance(source["asset_id"], str) or not source["asset_id"]:
            raise ValueError("Invalid land-cover asset ID.")

        if not isinstance(source["band"], str) or not source["band"]:
            raise ValueError("Invalid land-cover band.")

        if not isinstance(source["year"], int):
            raise ValueError("Invalid land-cover year.")

        if source["image_count"] != 1:
            raise ValueError("Expected a single-image land-cover export.")

        if source["selection_strategy"] != "single_image":
            raise ValueError("Unexpected land-cover image selection strategy.")

        # Validate export grid metadata.
        export_grid = metadata["export_grid"]

        if not isinstance(export_grid, dict):
            raise ValueError("Invalid land-cover export grid metadata.")

        required_grid_keys = (
            "crs",
            "resolution",
            "width",
            "height",
            "nodata",
        )

        missing_grid = [key for key in required_grid_keys if key not in export_grid]

        if missing_grid:
            raise ValueError(f"Land-cover export grid is incomplete: {missing_grid}")

        return metadata

    def run(self) -> dict[str, Any]:
        """Download and validate the exported land-cover raster."""

        metadata = self._load_metadata()

        # Create predictor output directory.
        output_directory = self.paths.create("predictors") / self.OUTPUT_DIRECTORY
        output_directory.mkdir(parents=True, exist_ok=True)

        output_path = output_directory / metadata["output_name"]

        result = self.downloader.download(
            task_id=metadata["task_id"],
            filename=metadata["filename"],
            output_path=output_path,
            drive_folder=metadata["drive_folder"],
        )

        result["source"] = metadata["source"]
        result["output_name"] = metadata["output_name"]

        return result
