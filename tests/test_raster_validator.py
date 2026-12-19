import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from pocut.validation.raster_validator import RasterValidator


@pytest.fixture
def validator() -> RasterValidator:
    return RasterValidator()


def create_raster(
    path,
    width=100,
    height=100,
    crs="EPSG:32647",
    resolution=10,
    nodata=-9999,
    count=1,
    origin=(300000, 600000),
):
    """Create a synthetic GeoTIFF for testing."""
    transform = from_origin(
        origin[0],
        origin[1],
        resolution,
        resolution,
    )

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dataset:
        dataset.write(np.ones((count, height, width), dtype=np.float32))

    return path


def test_inspect_valid_raster(tmp_path, validator):
    raster_path = create_raster(tmp_path / "valid.tif")

    metadata, result = validator.inspect(raster_path)

    assert metadata is not None
    assert result.is_valid
    assert not result.errors
    assert metadata.crs == "EPSG:32647"
    assert metadata.width == 100
    assert metadata.height == 100
    assert metadata.band_count == 1
    assert metadata.resolution == (10.0, 10.0)
    assert metadata.nodata == -9999.0


def test_inspect_missing_raster(validator, tmp_path):
    metadata, result = validator.inspect(tmp_path / "missing.tif")

    assert metadata is None
    assert not result.is_valid
    assert result.errors


def test_inspect_raster_without_crs(tmp_path, validator):
    raster_path = create_raster(
        tmp_path / "no_crs.tif",
        crs=None,
    )

    metadata, result = validator.inspect(raster_path)

    assert metadata is not None
    assert not result.is_valid
    assert any("CRS is undefined" in error for error in result.errors)


def test_inspect_raster_with_different_crs(
    tmp_path,
    validator,
):
    raster_path = create_raster(
        tmp_path / "different_crs.tif",
        crs="EPSG:4326",
    )

    metadata, result = validator.inspect(raster_path)

    assert metadata is not None
    assert result.is_valid
    assert result.warnings
    assert metadata.crs == "EPSG:4326"


def test_inspect_raster_with_different_nodata(
    tmp_path,
    validator,
):
    raster_path = create_raster(
        tmp_path / "different_nodata.tif",
        nodata=-32768,
    )

    metadata, result = validator.inspect(raster_path)

    assert metadata is not None
    assert result.is_valid
    assert any("differs from Pocut NoData" in warning for warning in result.warnings)


def test_inspect_raster_without_nodata(
    tmp_path,
    validator,
):
    raster_path = create_raster(
        tmp_path / "without_nodata.tif",
        nodata=None,
    )

    metadata, result = validator.inspect(raster_path)

    assert metadata is not None
    assert result.is_valid
    assert any("NoData" in warning for warning in result.warnings)


def test_validate_expected_band_count(tmp_path, validator):
    raster_path = create_raster(
        tmp_path / "multiband.tif",
        count=3,
    )

    result = validator.validate_raster(
        raster_path,
        expected_bands=3,
    )

    assert result.is_valid


def test_validate_unexpected_band_count(tmp_path, validator):
    raster_path = create_raster(
        tmp_path / "multiband.tif",
        count=3,
    )

    result = validator.validate_raster(
        raster_path,
        expected_bands=6,
    )

    assert not result.is_valid
    assert any("Expected 6 bands" in error for error in result.errors)


def test_validate_matching_grid(tmp_path, validator):
    reference = create_raster(tmp_path / "reference.tif")
    candidate = create_raster(tmp_path / "candidate.tif")

    result = validator.validate_grid(reference, candidate)

    assert result.is_valid
    assert not result.errors


def test_validate_different_grid_dimensions(
    tmp_path,
    validator,
):
    reference = create_raster(
        tmp_path / "reference.tif",
        width=100,
        height=100,
    )
    candidate = create_raster(
        tmp_path / "candidate.tif",
        width=200,
        height=100,
    )

    result = validator.validate_grid(reference, candidate)

    assert not result.is_valid
    assert any("dimensions" in error for error in result.errors)


def test_validate_different_grid_resolution(
    tmp_path,
    validator,
):
    reference = create_raster(
        tmp_path / "reference.tif",
        resolution=10,
    )
    candidate = create_raster(
        tmp_path / "candidate.tif",
        resolution=20,
    )

    result = validator.validate_grid(reference, candidate)

    assert not result.is_valid
    assert result.errors


def test_validate_different_grid_origin(
    tmp_path,
    validator,
):
    reference = create_raster(
        tmp_path / "reference.tif",
        origin=(300000, 600000),
    )
    candidate = create_raster(
        tmp_path / "candidate.tif",
        origin=(300100, 600000),
    )

    result = validator.validate_grid(reference, candidate)

    assert not result.is_valid
    assert any("transform" in error for error in result.errors)


def test_validate_different_grid_crs(
    tmp_path,
    validator,
):
    reference = create_raster(
        tmp_path / "reference.tif",
        crs="EPSG:32647",
    )
    candidate = create_raster(
        tmp_path / "candidate.tif",
        crs="EPSG:32648",
    )

    result = validator.validate_grid(reference, candidate)

    assert not result.is_valid
    assert any("CRS" in error for error in result.errors)
