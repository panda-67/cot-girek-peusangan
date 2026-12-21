import json
from typing import Any, ClassVar

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.gee.gee_initializer import GEEInitializer


class GEEExporter:
    """Export Earth Engine images using the project's common analysis grid."""

    GRID_FILENAME: ClassVar[str] = "common_grid.json"
    GRID_DIRECTORY: ClassVar[str] = "alignment"
    DRIVE_FOLDER: ClassVar[str] = "POCUT"

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.ee = GEEInitializer(config).initialize()
        self.grid = self._load_grid()

    def _load_grid(self) -> dict[str, Any]:
        """Load and validate the common grid specification."""

        grid_path = self.paths.get(self.GRID_DIRECTORY) / self.GRID_FILENAME

        if not grid_path.is_file():
            raise FileNotFoundError(f"Common grid specification not found: {grid_path}")

        with grid_path.open("r", encoding="utf-8") as file:
            grid = json.load(file)

        required_keys = (
            "crs",
            "resolution",
            "nodata",
            "transform",
            "width",
            "height",
            "bounds",
        )

        missing = [key for key in required_keys if key not in grid]

        if missing:
            raise ValueError(f"Common grid is missing required keys: {missing}")

        if grid["crs"] != self.config.spatial["crs"]:
            raise ValueError("Common grid CRS does not match project configuration.")

        if grid["resolution"] != self.config.spatial["resolution"]:
            raise ValueError(
                "Common grid resolution does not match project configuration."
            )

        if grid["nodata"] != self.config.spatial["nodata"]:
            raise ValueError("Common grid NoData does not match project configuration.")

        if len(grid["transform"]) != 6:
            raise ValueError("Common grid transform must contain six values.")

        if len(grid["bounds"]) != 4:
            raise ValueError("Common grid bounds must contain four values.")

        return grid

    def export(
        self,
        image: Any,
        description: str,
        filename: str,
        roi: Any,
        drive_folder: str | None = None,
    ) -> dict[str, Any]:
        """Submit an Earth Engine image export using the common grid."""

        if not description.strip() or not filename.strip():
            raise ValueError("Export description and filename cannot be empty.")

        nodata = self.grid["nodata"]

        export_image = (
            image.toFloat().clip(roi).unmask(value=nodata, sameFootprint=False)
        )

        min_x, min_y, max_x, max_y = self.grid["bounds"]

        region = self.ee.Geometry.Rectangle(
            coords=[min_x, min_y, max_x, max_y],
            proj=self.grid["crs"],
            geodesic=False,
        )

        task = self.ee.batch.Export.image.toDrive(
            image=export_image,
            description=description,
            folder=drive_folder or self.DRIVE_FOLDER,
            fileNamePrefix=filename,
            region=region,
            crs=self.grid["crs"],
            crsTransform=self.grid["transform"],
            maxPixels=1e13,
            fileFormat="GeoTIFF",
            formatOptions={"noData": nodata},
        )

        task.start()

        status = task.status()

        return {
            "description": description,
            "filename": filename,
            "task_id": status.get("id", task.id),
            "state": status.get("state"),
            "drive_folder": drive_folder or self.DRIVE_FOLDER,
            "grid": {
                "crs": self.grid["crs"],
                "resolution": self.grid["resolution"],
                "width": self.grid["width"],
                "height": self.grid["height"],
                "nodata": nodata,
            },
        }
