import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from pocut.core.spatial import SpatialConfig
from pocut.validation.raster_validator import (
    RasterMetadata,
    RasterValidator,
)
from pocut.validation.spatial_validator import ValidationResult
from pocut.validation.vector_validator import (
    VectorMetadata,
    VectorValidator,
)


@dataclass
class DatasetValidation:
    """Validation record for an individual dataset."""

    path: str
    dataset_type: str
    is_valid: bool
    metadata: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ValidationSummary:
    """Aggregated validation results."""

    project: str
    generated_at: str
    total_datasets: int
    valid_datasets: int
    invalid_datasets: int
    total_errors: int
    total_warnings: int
    datasets: list[DatasetValidation] = field(default_factory=list)


class ValidationSuite:
    """Coordinate raster and vector dataset validation."""

    RASTER_EXTENSIONS: ClassVar[set[str]] = {
        ".tif",
        ".tiff",
        ".img",
        ".vrt",
    }

    VECTOR_EXTENSIONS: ClassVar[set[str]] = {
        ".shp",
        ".gpkg",
        ".geojson",
        ".json",
        ".fgb",
        ".gml",
    }

    def __init__(
        self,
        project_name: str,
        config: SpatialConfig | None = None,
    ) -> None:
        self.project_name = project_name
        self.config = config or SpatialConfig()

        self.raster_validator = RasterValidator(self.config)
        self.vector_validator = VectorValidator(self.config)

        self._records: list[DatasetValidation] = []

    @staticmethod
    def _metadata_to_dict(
        metadata: RasterMetadata | VectorMetadata,
    ) -> dict[str, Any]:
        """Convert metadata dataclass into a JSON-compatible dictionary."""

        result = asdict(metadata)

        if isinstance(result.get("path"), Path):
            result["path"] = str(result["path"])

        if isinstance(result.get("transform"), tuple):
            result["transform"] = list(result["transform"])

        return result

    def _store_record(self, record: DatasetValidation) -> None:
        """Store a validation record without duplicating dataset paths."""
        target = Path(record.path).expanduser().resolve()

        for index, existing in enumerate(self._records):
            existing_path = Path(existing.path).expanduser().resolve()

            if existing_path == target:
                self._records[index] = record
                return

        self._records.append(record)

    def validate_dataset(
        self,
        path: Path | str,
    ) -> DatasetValidation:
        """Validate a dataset based on its file extension."""

        dataset_path = Path(path).expanduser().resolve()
        extension = dataset_path.suffix.lower()

        metadata: RasterMetadata | VectorMetadata | None
        result: ValidationResult

        if extension in self.RASTER_EXTENSIONS:
            dataset_type = "raster"
            metadata, result = self.raster_validator.inspect(dataset_path)

        elif extension in self.VECTOR_EXTENSIONS:
            dataset_type = "vector"
            metadata, result = self.vector_validator.inspect(dataset_path)

        else:
            record = DatasetValidation(
                path=str(dataset_path),
                dataset_type="unsupported",
                is_valid=False,
                errors=[f"Unsupported dataset extension: {extension}"],
            )

            self._records.append(record)
            return record

        record = DatasetValidation(
            path=str(dataset_path),
            dataset_type=dataset_type,
            is_valid=result.is_valid,
            metadata=(
                self._metadata_to_dict(metadata) if metadata is not None else None
            ),
            errors=result.errors.copy(),
            warnings=result.warnings.copy(),
        )

        self._store_record(record)

        return record

    def validate_many(
        self,
        paths: Sequence[Path | str],
    ) -> list[DatasetValidation]:
        """Validate multiple datasets."""

        return [self.validate_dataset(path) for path in paths]

    def summarize(self) -> ValidationSummary:
        """Generate an aggregated validation summary."""

        valid_count = sum(record.is_valid for record in self._records)

        return ValidationSummary(
            project=self.project_name,
            generated_at=datetime.now(UTC).isoformat(),
            total_datasets=len(self._records),
            valid_datasets=valid_count,
            invalid_datasets=(len(self._records) - valid_count),
            total_errors=sum(len(record.errors) for record in self._records),
            total_warnings=sum(len(record.warnings) for record in self._records),
            datasets=self._records.copy(),
        )

    def export_json(
        self,
        output_path: Path | str,
    ) -> Path:
        """Export validation summary as JSON."""

        output = Path(output_path).expanduser().resolve()
        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary = self.summarize()

        with output.open("w", encoding="utf-8") as file:
            json.dump(
                asdict(summary),
                file,
                indent=4,
                ensure_ascii=False,
            )

        return output

    def discover_datasets(
        self,
        directory: Path | str,
        recursive: bool = True,
    ) -> list[Path]:
        """Discover supported raster and vector datasets."""

        root = Path(directory).expanduser().resolve()

        if not root.exists():
            raise FileNotFoundError(f"Directory does not exist: {root}")

        if not root.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {root}")

        iterator = root.rglob("*") if recursive else root.iterdir()

        datasets = [
            path
            for path in iterator
            if path.is_file()
            and path.suffix.lower() in (self.RASTER_EXTENSIONS | self.VECTOR_EXTENSIONS)
        ]

        return sorted(
            datasets,
            key=lambda path: str(path).lower(),
        )

    def validate_directory(
        self,
        directory: Path | str,
        recursive: bool = True,
    ) -> list[DatasetValidation]:
        """Discover and validate datasets in a directory."""

        datasets = self.discover_datasets(
            directory=directory,
            recursive=recursive,
        )

        return self.validate_many(datasets)
