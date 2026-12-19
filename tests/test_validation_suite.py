import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

from pocut.validation.validation_suite import ValidationSuite


def create_raster(path):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="float32",
        crs="EPSG:32647",
        transform=from_origin(
            300000,
            600000,
            10,
            10,
        ),
        nodata=-9999,
    ) as dataset:
        dataset.write(np.ones((1, 10, 10), dtype=np.float32))

    return path


def create_vector(path):
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[
            Point(300000, 600000),
            Point(300100, 600100),
        ],
        crs="EPSG:32647",
    )

    gdf.to_file(path, driver="GPKG")

    return path


def test_validate_raster(tmp_path):
    raster_path = create_raster(tmp_path / "test.tif")

    suite = ValidationSuite(project_name="Test Project")

    record = suite.validate_dataset(raster_path)

    assert record.is_valid
    assert record.dataset_type == "raster"
    assert record.metadata is not None


def test_validate_vector(tmp_path):
    vector_path = create_vector(tmp_path / "test.gpkg")

    suite = ValidationSuite(project_name="Test Project")

    record = suite.validate_dataset(vector_path)

    assert record.is_valid
    assert record.dataset_type == "vector"
    assert record.metadata is not None


def test_validate_unsupported_dataset(tmp_path):
    unsupported_path = tmp_path / "data.xyz"
    unsupported_path.write_text(
        "unsupported",
        encoding="utf-8",
    )

    suite = ValidationSuite(project_name="Test Project")

    record = suite.validate_dataset(unsupported_path)

    assert not record.is_valid
    assert record.dataset_type == "unsupported"
    assert record.errors


def test_validate_multiple_datasets(tmp_path):
    raster_path = create_raster(tmp_path / "test.tif")
    vector_path = create_vector(tmp_path / "test.gpkg")

    suite = ValidationSuite(project_name="Test Project")

    records = suite.validate_many(
        [
            raster_path,
            vector_path,
        ]
    )

    assert len(records) == 2
    assert all(record.is_valid for record in records)


def test_validation_summary(tmp_path):
    raster_path = create_raster(tmp_path / "test.tif")

    suite = ValidationSuite(project_name="Test Project")

    suite.validate_dataset(raster_path)

    summary = suite.summarize()

    assert summary.project == "Test Project"
    assert summary.total_datasets == 1
    assert summary.valid_datasets == 1
    assert summary.invalid_datasets == 0


def test_export_validation_json(tmp_path):
    raster_path = create_raster(tmp_path / "test.tif")

    suite = ValidationSuite(project_name="Test Project")

    suite.validate_dataset(raster_path)

    output_path = tmp_path / "reports" / "validation.json"

    exported_path = suite.export_json(output_path)

    assert exported_path.is_file()

    import json

    with exported_path.open(encoding="utf-8") as file:
        report = json.load(file)

    assert report["project"] == "Test Project"
    assert report["total_datasets"] == 1
    with output_path.open(encoding="utf-8") as file:
        exported = json.load(file)

    assert exported["project"] == "Test Project"
    assert exported["total_datasets"] == 1
    assert len(exported["datasets"]) == 1

    assert exported["total_datasets"] == (
        exported["valid_datasets"] + exported["invalid_datasets"]
    )


def test_discover_datasets(tmp_path):
    raster_path = create_raster(tmp_path / "raster.tif")

    vector_path = create_vector(tmp_path / "vector.gpkg")

    suite = ValidationSuite(project_name="Test Project")

    datasets = suite.discover_datasets(tmp_path)

    assert raster_path in datasets
    assert vector_path in datasets
    assert len(datasets) == 2


def test_discover_datasets_recursively(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()

    raster_path = create_raster(nested / "raster.tif")

    suite = ValidationSuite(project_name="Test Project")

    datasets = suite.discover_datasets(
        tmp_path,
        recursive=True,
    )

    assert raster_path in datasets


def test_discover_datasets_non_recursive(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()

    create_raster(nested / "raster.tif")

    suite = ValidationSuite(project_name="Test Project")

    datasets = suite.discover_datasets(
        tmp_path,
        recursive=False,
    )

    assert datasets == []


def test_discover_missing_directory(tmp_path):
    suite = ValidationSuite(project_name="Test Project")

    with pytest.raises(FileNotFoundError):
        suite.discover_datasets(tmp_path / "missing")


def test_validate_directory(tmp_path):
    create_raster(tmp_path / "raster.tif")
    create_vector(tmp_path / "vector.gpkg")

    suite = ValidationSuite(project_name="Test Project")

    records = suite.validate_directory(tmp_path)

    assert len(records) == 2
    assert all(record.is_valid for record in records)

    summary = suite.summarize()

    assert summary.total_datasets == 2
    assert summary.valid_datasets == 2
    assert summary.invalid_datasets == 0


def test_validate_dataset_does_not_duplicate_records(tmp_path):
    raster_path = tmp_path / "sample.tif"
    create_raster(raster_path)

    suite = ValidationSuite(project_name="Test Project")

    suite.validate_dataset(raster_path)
    suite.validate_dataset(raster_path)

    assert len(suite._records) == 1


def test_revalidation_replaces_existing_record(tmp_path):
    raster_path = tmp_path / "sample.tif"
    create_raster(raster_path)

    suite = ValidationSuite(project_name="Test Project")

    first = suite.validate_dataset(raster_path)
    second = suite.validate_dataset(raster_path)

    assert len(suite._records) == 1
    assert suite._records[0] is second
    assert first.path == second.path


def test_validation_summary_consistency(tmp_path):
    raster_path = tmp_path / "valid.tif"
    unsupported_path = tmp_path / "invalid.xyz"

    create_raster(raster_path)
    unsupported_path.touch()

    suite = ValidationSuite(project_name="Test Project")

    suite.validate_dataset(raster_path)
    suite.validate_dataset(unsupported_path)

    summary = suite.summarize()

    assert summary.total_datasets == 2
    assert summary.valid_datasets == 1
    assert summary.invalid_datasets == 1

    assert summary.total_datasets == (summary.valid_datasets + summary.invalid_datasets)

    assert summary.total_errors == sum(
        len(record.errors) for record in summary.datasets
    )

    assert summary.total_warnings == sum(
        len(record.warnings) for record in summary.datasets
    )
