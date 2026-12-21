import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any, ClassVar

import rasterio
from affine import Affine
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from pocut.core.config import ProjectConfig
from pocut.core.google_oauth import GoogleOAuth
from pocut.core.paths import PathManager
from pocut.gee.gee_initializer import GEEInitializer


class RasterDownloader:
    """Download and validate Earth Engine exports from Google Drive."""

    GRID_FILENAME: ClassVar[str] = "common_grid.json"
    GRID_DIRECTORY: ClassVar[str] = "alignment"

    DRIVE_SCOPE: ClassVar[str] = "https://www.googleapis.com/auth/drive.readonly"

    DRIVE_FOLDER: ClassVar[str] = "POCUT"

    POLL_INTERVAL: ClassVar[int] = 30
    TASK_TIMEOUT: ClassVar[int] = 3600

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)

        self.ee = GEEInitializer(config).initialize()
        self.grid = self._load_grid()

        self.drive = self._initialize_drive()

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
            raise ValueError("Common grid CRS does not match project config.")

        if grid["resolution"] != self.config.spatial["resolution"]:
            raise ValueError("Common grid resolution does not match project config.")

        if grid["nodata"] != self.config.spatial["nodata"]:
            raise ValueError("Common grid NoData does not match project config.")

        if len(grid["transform"]) != 6 or len(grid["bounds"]) != 4:
            raise ValueError("Invalid common grid transform or bounds.")

        return grid

    def _initialize_drive(self) -> Any:
        credentials = GoogleOAuth(self.config).authenticate()

        return build(
            "drive",
            "v3",
            credentials=credentials,
            cache_discovery=False,
        )

    def _wait_for_task(self, task_id: str) -> dict[str, Any]:
        """Wait until an Earth Engine export task finishes."""

        start_time = time.monotonic()

        while True:
            statuses = self.ee.data.getTaskStatus(task_id)

            if not statuses:
                raise RuntimeError(f"Earth Engine task not found: {task_id}")

            status = statuses[0]
            state = status.get("state")

            print(f"Export task status: {state}")

            if state == "COMPLETED":
                return status

            if state in ("FAILED", "CANCELLED"):
                raise RuntimeError(
                    f"Earth Engine export failed: {status.get('error_message', state)}"
                )

            elapsed = time.monotonic() - start_time

            if elapsed >= self.TASK_TIMEOUT:
                raise TimeoutError(
                    f"Task {task_id} did not finish within {self.TASK_TIMEOUT} seconds."
                )

            time.sleep(self.POLL_INTERVAL)

    @staticmethod
    def _escape_drive_query(value: str) -> str:
        """Escape a value used in Google Drive API query syntax."""

        return value.replace("\\", "\\\\").replace("'", "\\'")

    def _find_drive_folder(self, folder_name: str) -> str:
        """Find a Google Drive folder by its exact name."""

        escaped_name = self._escape_drive_query(folder_name)

        response = (
            self.drive.files()
            .list(
                q=(
                    f"name = '{escaped_name}' "
                    "and mimeType = 'application/vnd.google-apps.folder' "
                    "and trashed = false"
                ),
                fields="files(id, name)",
                pageSize=100,
            )
            .execute()
        )

        folders = response.get("files", [])

        if not folders:
            raise FileNotFoundError(f"Google Drive folder not found: {folder_name}")

        if len(folders) > 1:
            raise RuntimeError(
                f"Multiple Google Drive folders named '{folder_name}'. "
                "Use a unique folder name."
            )

        return folders[0]["id"]

    def _find_export_file(
        self,
        filename: str,
        folder_id: str,
    ) -> dict[str, str]:
        """Find the exported GeoTIFF or ZIP file in Google Drive."""

        response = (
            self.drive.files()
            .list(
                q=(f"'{folder_id}' in parents and trashed = false"),
                fields="files(id, name, mimeType, size)",
                pageSize=1000,
            )
            .execute()
        )

        candidates = [
            item
            for item in response.get("files", [])
            if item["name"].startswith(filename)
            and item["name"].lower().endswith((".tif", ".tiff", ".zip"))
        ]

        if not candidates:
            raise FileNotFoundError(f"No export file found for prefix: {filename}")

        if len(candidates) > 1:
            raise RuntimeError(
                f"Multiple export files found for '{filename}'. "
                "Automatic merging of raster shards is not enabled."
            )

        return candidates[0]

    def _download_file(
        self,
        file_id: str,
        destination: Path,
    ) -> None:
        """Download a Google Drive file to a local temporary path."""

        request = self.drive.files().get_media(fileId=file_id)

        with destination.open("wb") as file:
            downloader = MediaIoBaseDownload(file, request)

            done = False

            while not done:
                status, done = downloader.next_chunk()

                if status:
                    print(f"Download progress: {status.progress() * 100:.1f}%")

    @staticmethod
    def _extract_tiff(
        source: Path,
        destination: Path,
    ) -> None:
        """Extract a single GeoTIFF from a ZIP archive."""

        if not zipfile.is_zipfile(source):
            source.replace(destination)
            return

        with zipfile.ZipFile(source) as archive:
            tif_files = [
                name
                for name in archive.namelist()
                if name.lower().endswith((".tif", ".tiff")) and not name.endswith("/")
            ]

            if len(tif_files) != 1:
                raise RuntimeError(
                    f"Expected one GeoTIFF in archive, found {len(tif_files)}."
                )

            with archive.open(tif_files[0]) as source_file:
                with destination.open("wb") as destination_file:
                    while chunk := source_file.read(1024 * 1024):
                        destination_file.write(chunk)

    def _validate_raster(self, raster_path: Path) -> dict[str, Any]:
        """Validate the downloaded raster against the common grid."""

        expected_transform = Affine(*self.grid["transform"])
        expected_bounds = self.grid["bounds"]
        expected_resolution = self.grid["resolution"]

        with rasterio.open(raster_path) as src:
            if src.count < 1:
                raise ValueError("Raster contains no bands.")

            if src.crs is None or src.crs.to_string() != self.grid["crs"]:
                raise ValueError(f"CRS mismatch: {src.crs} != {self.grid['crs']}")

            if src.width != self.grid["width"] or src.height != self.grid["height"]:
                raise ValueError(
                    f"Dimension mismatch: "
                    f"{src.width}x{src.height} != "
                    f"{self.grid['width']}x{self.grid['height']}"
                )

            if not math.isclose(
                src.res[0], expected_resolution, abs_tol=1e-7
            ) or not math.isclose(src.res[1], expected_resolution, abs_tol=1e-7):
                raise ValueError(f"Resolution mismatch: {src.res}")

            if not src.transform.almost_equals(expected_transform, precision=1e-7):
                raise ValueError(f"Affine transform mismatch: {src.transform}")

            actual_bounds = (
                src.bounds.left,
                src.bounds.bottom,
                src.bounds.right,
                src.bounds.top,
            )

            if any(
                not math.isclose(
                    actual,
                    expected,
                    abs_tol=1e-6,
                )
                for actual, expected in zip(actual_bounds, expected_bounds, strict=True)
            ):
                raise ValueError(f"Extent mismatch: {actual_bounds}")

            if src.nodata is None or not math.isclose(
                src.nodata,
                self.grid["nodata"],
                abs_tol=1e-7,
            ):
                raise ValueError(f"NoData mismatch: {src.nodata}")

            return {
                "crs": src.crs.to_string(),
                "resolution": src.res,
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "nodata": src.nodata,
                "bounds": list(actual_bounds),
                "transform": list(src.transform)[:6],
            }

    def download(
        self,
        task_id: str,
        filename: str,
        output_path: Path | str,
        drive_folder: str | None = None,
    ) -> dict[str, Any]:
        """Wait for export, download, extract and validate the raster."""

        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists():
            raise FileExistsError(f"Output raster already exists: {output_path}")

        temporary_path = output_path.with_name(f".{output_path.name}.download")

        try:
            self._wait_for_task(task_id)

            folder_id = self._find_drive_folder(drive_folder or self.DRIVE_FOLDER)

            drive_file = self._find_export_file(
                filename=filename,
                folder_id=folder_id,
            )

            print(f"Downloading: {drive_file['name']}")

            self._download_file(
                file_id=drive_file["id"],
                destination=temporary_path,
            )

            self._extract_tiff(
                source=temporary_path,
                destination=output_path,
            )

            validation = self._validate_raster(output_path)

            print("Raster download and validation successful.")
            print("Output:", output_path)

            return {
                "status": "SUCCESS",
                "task_id": task_id,
                "drive_file": drive_file["name"],
                "path": str(output_path),
                "validation": validation,
            }

        except Exception:
            if output_path.exists():
                output_path.unlink()

            raise

        finally:
            if temporary_path.exists():
                temporary_path.unlink()
