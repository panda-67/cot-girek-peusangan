"""Terrain derivative generation workflow."""

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import rasterio
from affine import Affine

from pocut.core.config import ProjectConfig
from pocut.core.logger import PocutLogger
from pocut.core.paths import PathManager


class TerrainDerivatives:
    """Generate and validate terrain predictors from the configured DEM."""

    GRID_FILENAME: ClassVar[str] = "common_grid.json"
    GRID_DIRECTORY: ClassVar[str] = "alignment"
    DEM_METADATA_FILENAME: ClassVar[str] = "dem_export.json"

    OUTPUT_DIRECTORY: ClassVar[str] = "terrain"
    INTERIM_DIRECTORY: ClassVar[str] = "terrain"

    SLOPE_FILENAME: ClassVar[str] = "slope.tif"
    ASPECT_FILENAME: ClassVar[str] = "aspect.tif"
    ASPECT_SIN_FILENAME: ClassVar[str] = "aspect_sin.tif"
    ASPECT_COS_FILENAME: ClassVar[str] = "aspect_cos.tif"
    REPORT_FILENAME: ClassVar[str] = "terrain_validation.json"

    GDALDEM_EXECUTABLE: ClassVar[str] = "gdaldem"
    GDAL_ALGORITHM: ClassVar[str] = "Horn"
    VERTICAL_SCALE: ClassVar[float] = 1.0
    FLAT_TOLERANCE: ClassVar[float] = 1e-6

    OUTPUT_DTYPE: ClassVar[str] = "float32"
    COMPRESSION: ClassVar[str] = "deflate"
    PREDICTOR: ClassVar[int] = 3

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.paths = PathManager(config)
        self.logger = PocutLogger.get_logger(self.paths.get("logs"))

        self.grid = self._load_grid()
        self.nodata = float(self.config.spatial["nodata"])

        self.gdaldem_path = shutil.which(self.GDALDEM_EXECUTABLE)

        if self.gdaldem_path is None:
            raise FileNotFoundError(
                f"GDAL utility not found: {self.GDALDEM_EXECUTABLE}"
            )

    def _load_grid(self) -> dict[str, Any]:
        """Load and validate the project common grid."""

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
            raise ValueError(f"Common grid is missing keys: {missing}")

        if grid["crs"] != self.config.spatial["crs"]:
            raise ValueError("Common grid CRS does not match project config.")

        if grid["resolution"] != self.config.spatial["resolution"]:
            raise ValueError("Common grid resolution does not match project config.")

        if grid["nodata"] != self.config.spatial["nodata"]:
            raise ValueError("Common grid NoData does not match project config.")

        if len(grid["transform"]) != 6 or len(grid["bounds"]) != 4:
            raise ValueError("Invalid common grid transform or bounds.")

        return grid

    def _load_dem_path(self) -> Path:
        """Resolve the DEM filename from the persisted export metadata."""

        metadata_path = self.paths.get("interim") / self.DEM_METADATA_FILENAME

        if not metadata_path.is_file():
            raise FileNotFoundError(f"DEM export metadata not found: {metadata_path}")

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        filename = metadata.get("filename")

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("Invalid DEM filename in export metadata.")

        if metadata.get("state") in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"DEM export failed: {metadata.get('state')}")

        dem_filename = Path(filename).name

        if Path(dem_filename).suffix.lower() not in (".tif", ".tiff"):
            dem_filename = f"{dem_filename}.tif"

        dem_path = self.paths.get("raw_dem") / dem_filename

        if not dem_path.is_file():
            raise FileNotFoundError(f"DEM raster not found: {dem_path}")

        return dem_path

    def _validate_grid(self, raster_path: Path) -> dict[str, Any]:
        """Validate raster spatial properties against the common grid."""

        expected_transform = Affine(*self.grid["transform"])
        expected_bounds = self.grid["bounds"]
        expected_resolution = float(self.grid["resolution"])

        with rasterio.open(raster_path) as src:
            if src.count != 1:
                raise ValueError(f"Expected one raster band: {raster_path}")

            if src.crs is None or src.crs.to_string() != self.grid["crs"]:
                raise ValueError(f"CRS mismatch in {raster_path}: {src.crs}")

            if src.width != self.grid["width"] or src.height != self.grid["height"]:
                raise ValueError(
                    f"Dimension mismatch in {raster_path}: {src.width}x{src.height}"
                )

            if not math.isclose(
                src.res[0], expected_resolution, abs_tol=1e-7
            ) or not math.isclose(src.res[1], expected_resolution, abs_tol=1e-7):
                raise ValueError(f"Resolution mismatch in {raster_path}: {src.res}")

            if not src.transform.almost_equals(expected_transform, precision=1e-7):
                raise ValueError(f"Affine transform mismatch in {raster_path}")

            actual_bounds = (
                src.bounds.left,
                src.bounds.bottom,
                src.bounds.right,
                src.bounds.top,
            )

            if any(
                not math.isclose(actual, expected, abs_tol=1e-6)
                for actual, expected in zip(actual_bounds, expected_bounds, strict=True)
            ):
                raise ValueError(f"Extent mismatch in {raster_path}: {actual_bounds}")

            if src.nodata is None or not math.isclose(
                src.nodata, self.nodata, abs_tol=1e-7
            ):
                raise ValueError(f"NoData mismatch in {raster_path}: {src.nodata}")

            return {
                "crs": src.crs.to_string(),
                "resolution": list(src.res),
                "width": src.width,
                "height": src.height,
                "nodata": src.nodata,
                "bounds": list(actual_bounds),
                "transform": list(src.transform)[:6],
            }

    def _run_gdaldem(
        self,
        operation: str,
        input_path: Path,
        output_path: Path,
    ) -> None:
        """Execute a GDAL terrain operation."""

        command = [
            self.gdaldem_path,
            operation,
            "-alg",
            self.GDAL_ALGORITHM,
        ]

        if operation == "slope":
            command.extend(["-s", str(self.VERTICAL_SCALE)])

        command.extend(
            [
                "-compute_edges",
                "-co",
                "COMPRESS=DEFLATE",
                "-co",
                "PREDICTOR=3",
                "-co",
                "TILED=YES",
                "-of",
                "GTiff",
                str(input_path),
                str(output_path),
            ]
        )

        self.logger.info("Running GDAL operation: %s", operation)

        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )

        if not output_path.is_file():
            raise RuntimeError(f"GDAL did not produce expected output: {output_path}")

    def _create_aspect_components(
        self,
        dem_path: Path,
        slope_path: Path,
        aspect_path: Path,
        sine_path: Path,
        cosine_path: Path,
    ) -> dict[str, int]:
        """Generate sine and cosine aspect rasters window by window."""

        flat_pixels = 0
        directional_pixels = 0

        with (
            rasterio.open(dem_path) as dem_src,
            rasterio.open(slope_path) as slope_src,
            rasterio.open(aspect_path) as aspect_src,
        ):
            profile = dem_src.profile.copy()
            profile.update(
                driver="GTiff",
                dtype=self.OUTPUT_DTYPE,
                count=1,
                nodata=self.nodata,
                compress=self.COMPRESSION,
                predictor=self.PREDICTOR,
                tiled=True,
            )

            with (
                rasterio.open(sine_path, "w", **profile) as sine_dst,
                rasterio.open(cosine_path, "w", **profile) as cosine_dst,
            ):
                for _, window in dem_src.block_windows(1):
                    dem = dem_src.read(1, window=window, masked=True)
                    slope = slope_src.read(1, window=window, masked=True)
                    aspect = aspect_src.read(1, window=window, masked=True)

                    dem_data = dem.filled(self.nodata)
                    slope_data = slope.filled(self.nodata)
                    aspect_data = aspect.filled(self.nodata)

                    dem_valid = ~np.ma.getmaskarray(dem) & np.isfinite(dem_data)

                    slope_valid = ~np.ma.getmaskarray(slope) & np.isfinite(slope_data)

                    aspect_valid = ~np.ma.getmaskarray(aspect) & np.isfinite(
                        aspect_data
                    )

                    if np.any(dem_valid & ~slope_valid):
                        raise ValueError(
                            "Slope contains unexpected NoData where DEM is valid."
                        )

                    flat = (
                        dem_valid
                        & slope_valid
                        & np.isclose(
                            slope_data,
                            0.0,
                            atol=self.FLAT_TOLERANCE,
                        )
                    )

                    directional = dem_valid & ~flat

                    if np.any(directional & ~aspect_valid):
                        raise ValueError(
                            "Aspect contains unexpected NoData on non-flat terrain."
                        )

                    sine = np.full(dem.shape, self.nodata, dtype=np.float32)
                    cosine = np.full(dem.shape, self.nodata, dtype=np.float32)

                    sine[flat] = 0.0
                    cosine[flat] = 0.0

                    radians = np.deg2rad(aspect_data)

                    sine[directional] = np.sin(radians[directional]).astype(np.float32)

                    cosine[directional] = np.cos(radians[directional]).astype(
                        np.float32
                    )

                    sine_dst.write(sine, 1, window=window)
                    cosine_dst.write(cosine, 1, window=window)

                    flat_pixels += int(np.count_nonzero(flat))
                    directional_pixels += int(np.count_nonzero(directional))

        return {
            "flat_pixels": flat_pixels,
            "directional_pixels": directional_pixels,
        }

    def _inspect_raster(self, raster_path: Path) -> dict[str, Any]:
        """Calculate raster statistics using bounded memory."""

        minimum = float("inf")
        maximum = float("-inf")
        total = 0.0
        valid_pixels = 0

        with rasterio.open(raster_path) as src:
            for _, window in src.block_windows(1):
                data = src.read(1, window=window, masked=True)
                values = data.compressed()

                if values.size == 0:
                    continue

                if not np.all(np.isfinite(values)):
                    raise ValueError(f"Non-finite values found in {raster_path}")

                minimum = min(minimum, float(np.min(values)))
                maximum = max(maximum, float(np.max(values)))
                total += float(np.sum(values, dtype=np.float64))
                valid_pixels += int(values.size)

            total_pixels = src.width * src.height

        if valid_pixels == 0:
            raise ValueError(f"Raster contains no valid pixels: {raster_path}")

        return {
            "valid_pixels": valid_pixels,
            "nodata_pixels": total_pixels - valid_pixels,
            "valid_coverage_percent": (valid_pixels / total_pixels) * 100.0,
            "minimum": minimum,
            "maximum": maximum,
            "mean": total / valid_pixels,
        }

    def run(self) -> dict[str, Any]:
        """Generate, validate and persist terrain predictors."""

        dem_path = self._load_dem_path()

        output_dir = self.paths.get("predictors") / self.OUTPUT_DIRECTORY
        interim_dir = self.paths.get("interim") / self.INTERIM_DIRECTORY

        output_dir.mkdir(parents=True, exist_ok=True)
        interim_dir.mkdir(parents=True, exist_ok=True)

        final_paths = {
            "slope": output_dir / self.SLOPE_FILENAME,
            "aspect": interim_dir / self.ASPECT_FILENAME,
            "aspect_sin": output_dir / self.ASPECT_SIN_FILENAME,
            "aspect_cos": output_dir / self.ASPECT_COS_FILENAME,
        }

        temporary_paths = {
            key: path.with_name(f".{path.stem}.tmp.tif")
            for key, path in final_paths.items()
        }

        report_path = output_dir / self.REPORT_FILENAME
        temporary_report = report_path.with_name(f".{report_path.name}.tmp")

        try:
            self.logger.info("Starting terrain derivative workflow.")
            self.logger.info("Input DEM: %s", dem_path)

            self._validate_grid(dem_path)

            self._run_gdaldem(
                "slope",
                dem_path,
                temporary_paths["slope"],
            )

            self._run_gdaldem(
                "aspect",
                dem_path,
                temporary_paths["aspect"],
            )

            for key in ("slope", "aspect"):
                self._validate_grid(temporary_paths[key])

            aspect_counts = self._create_aspect_components(
                dem_path=dem_path,
                slope_path=temporary_paths["slope"],
                aspect_path=temporary_paths["aspect"],
                sine_path=temporary_paths["aspect_sin"],
                cosine_path=temporary_paths["aspect_cos"],
            )

            validation = {}

            for key, path in temporary_paths.items():
                grid_validation = self._validate_grid(path)
                statistics = self._inspect_raster(path)

                validation[key] = {
                    "path": str(final_paths[key]),
                    "grid": grid_validation,
                    "statistics": statistics,
                }

            slope_stats = validation["slope"]["statistics"]

            if slope_stats["minimum"] < 0 or slope_stats["maximum"] > 90:
                raise ValueError("Slope values outside expected 0–90 degree range.")

            for key in ("aspect_sin", "aspect_cos"):
                stats = validation[key]["statistics"]

                if stats["minimum"] < -1.00001 or stats["maximum"] > 1.00001:
                    raise ValueError(f"Invalid aspect component range: {key}")

            report = {
                "status": "SUCCESS",
                "input_dem": str(dem_path),
                "algorithm": self.GDAL_ALGORITHM,
                "vertical_scale": self.VERTICAL_SCALE,
                "aspect_encoding": {
                    "flat_terrain_sin": 0.0,
                    "flat_terrain_cos": 0.0,
                    **aspect_counts,
                },
                "outputs": validation,
            }

            with temporary_report.open("w", encoding="utf-8") as file:
                json.dump(report, file, indent=4)

            for key, temporary_path in temporary_paths.items():
                temporary_path.replace(final_paths[key])

            temporary_report.replace(report_path)

            self.logger.info("Terrain derivative workflow completed successfully.")

            return {
                "status": "SUCCESS",
                "outputs": {key: str(path) for key, path in final_paths.items()},
                "report": str(report_path),
                "aspect_counts": aspect_counts,
            }

        except Exception:
            self.logger.exception("Terrain derivative workflow failed.")
            raise

        finally:
            for path in temporary_paths.values():
                if path.exists():
                    path.unlink()

            if temporary_report.exists():
                temporary_report.unlink()
