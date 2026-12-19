import json
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import pyogrio
import pyogrio.errors
import rasterio
import rasterio.errors


class DataInventory:
    """Inspect and inventory raw and processed geospatial datasets."""

    RASTER_EXTENSIONS: ClassVar[set[str]] = {
        ".tif",
        ".tiff",
        ".img",
        ".vrt",
        ".jp2",
    }

    VECTOR_EXTENSIONS: ClassVar[set[str]] = {
        ".shp",
        ".gpkg",
        ".geojson",
        ".json",
        ".gml",
        ".kml",
        ".fgb",
    }

    TABULAR_EXTENSIONS: ClassVar[set[str]] = {
        ".csv",
        ".xlsx",
        ".xls",
        ".parquet",
    }

    def __init__(self, project_root: Path | str) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.records: list[dict[str, Any]] = []

    def scan(
        self,
        directories: list[str | Path] | None = None,
    ) -> list[dict[str, Any]]:
        """Scan selected project directories recursively."""
        if directories is None:
            directories = [
                "data/raw",
                "data/interim",
                "data/processed",
            ]

        self.records = []

        files: set[Path] = set()

        for directory in directories:
            directory_path = self._resolve_path(directory)

            if not directory_path.exists():
                continue

            if directory_path.is_file():
                files.add(directory_path)
                continue

            files.update(path for path in directory_path.rglob("*") if path.is_file())

        for path in sorted(files):
            self.records.append(self.inspect(path))

        return self.records

    def inspect(self, path: Path | str) -> dict[str, Any]:
        """Inspect a single dataset without modifying its contents."""
        file_path = self._resolve_path(path)

        record: dict[str, Any] = {
            "file": str(file_path),
            "relative_path": self._relative_path(file_path),
            "filename": file_path.name,
            "extension": file_path.suffix.lower(),
            "size_bytes": (file_path.stat().st_size if file_path.is_file() else None),
            "category": "unknown",
            "status": "unsupported",
            "metadata": {},
        }

        if not file_path.is_file():
            record["status"] = "missing"
            return record

        extension = file_path.suffix.lower()

        try:
            if extension in self.RASTER_EXTENSIONS:
                record["category"] = "raster"
                record["metadata"] = self._inspect_raster(file_path)

            elif extension in self.VECTOR_EXTENSIONS:
                record["category"] = "vector"
                record["metadata"] = self._inspect_vector(file_path)

            elif extension in self.TABULAR_EXTENSIONS:
                record["category"] = "tabular"
                record["metadata"] = self._inspect_table(file_path)

            else:
                return record

            record["status"] = "success"

        except (
            rasterio.errors.RasterioError,
            pyogrio.errors.DataSourceError,
            OSError,
            ValueError,
            KeyError,
            ImportError,
        ) as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"

        return record

    def _inspect_raster(self, path: Path) -> dict[str, Any]:
        with rasterio.open(path) as dataset:
            return {
                "driver": dataset.driver,
                "crs": (dataset.crs.to_string() if dataset.crs is not None else None),
                "width": dataset.width,
                "height": dataset.height,
                "band_count": dataset.count,
                "resolution": list(dataset.res),
                "bounds": list(dataset.bounds),
                "transform": list(dataset.transform),
                "nodata": dataset.nodata,
                "dtypes": list(dataset.dtypes),
                "units": list(dataset.units),
            }

    def _inspect_vector(self, path: Path) -> dict[str, Any]:
        info = pyogrio.read_info(path)

        return {
            "driver": info.get("driver"),
            "crs": info.get("crs"),
            "feature_count": info.get("features"),
            "geometry_type": info.get("geometry_type"),
            "fields": list(info.get("fields", [])),
            "dtypes": list(info.get("dtypes", [])),
            "bounds": (
                list(info["total_bounds"])
                if info.get("total_bounds") is not None
                else None
            ),
        }

    def _inspect_table(self, path: Path) -> dict[str, Any]:
        extension = path.suffix.lower()

        if extension == ".csv":
            dataframe = pd.read_csv(path)
        elif extension in {".xlsx", ".xls"}:
            dataframe = pd.read_excel(path)
        elif extension == ".parquet":
            dataframe = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported table format: {extension}")

        return {
            "row_count": len(dataframe),
            "column_count": len(dataframe.columns),
            "columns": dataframe.columns.tolist(),
            "dtypes": {
                column: str(dtype) for column, dtype in dataframe.dtypes.items()
            },
        }

    def export_json(self, output_path: Path | str) -> Path:
        """Export the current inventory to a JSON report."""
        destination = self._resolve_path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "project": "POCUT",
            "project_root": str(self.project_root),
            "file_count": len(self.records),
            "successful": sum(record["status"] == "success" for record in self.records),
            "errors": sum(record["status"] == "error" for record in self.records),
            "unsupported": sum(
                record["status"] == "unsupported" for record in self.records
            ),
            "datasets": self.records,
        }

        with destination.open("w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        return destination

    def _resolve_path(self, path: Path | str) -> Path:
        candidate = Path(path).expanduser()

        if candidate.is_absolute():
            return candidate.resolve()

        return (self.project_root / candidate).resolve()

    def _relative_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.project_root))
        except ValueError:
            return str(path)
