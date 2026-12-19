import pytest

from pocut.core.spatial import SpatialConfig
from pocut.validation.spatial_validator import (
    SpatialValidator,
    ValidationResult,
)


@pytest.fixture
def validator() -> SpatialValidator:
    return SpatialValidator(SpatialConfig())


def test_validate_working_crs(validator: SpatialValidator) -> None:
    result = validator.validate_crs("EPSG:32647")

    assert isinstance(result, ValidationResult)
    assert result.is_valid
    assert not result.errors
    assert not result.warnings
    assert result.details["matches_working_crs"] is True


def test_validate_different_crs(validator: SpatialValidator) -> None:
    result = validator.validate_crs("EPSG:4326")

    assert result.is_valid
    assert not result.errors
    assert len(result.warnings) == 1
    assert result.details["matches_working_crs"] is False


def test_validate_missing_crs(validator: SpatialValidator) -> None:
    result = validator.validate_crs(None)

    assert not result.is_valid
    assert "Source CRS is undefined." in result.errors


def test_validate_invalid_crs(validator: SpatialValidator) -> None:
    result = validator.validate_crs("INVALID_CRS")

    assert not result.is_valid
    assert result.errors


def test_validate_valid_bounds(validator: SpatialValidator) -> None:
    result = validator.validate_bounds((250000, 500000, 350000, 600000))

    assert result.is_valid
    assert not result.errors


@pytest.mark.parametrize(
    "bounds",
    [
        None,
        (1, 2, 3),
        (10, 20, 5, 30),
        (10, 30, 20, 20),
        (float("nan"), 20, 30, 40),
        (10, 20, float("inf"), 40),
    ],
)
def test_validate_invalid_bounds(
    validator: SpatialValidator,
    bounds: tuple | None,
) -> None:
    result = validator.validate_bounds(bounds)

    assert not result.is_valid
    assert result.errors


def test_validate_scalar_resolution(
    validator: SpatialValidator,
) -> None:
    result = validator.validate_resolution(10)

    assert result.is_valid
    assert result.details["resolution"] == (10.0,)


def test_validate_pair_resolution(
    validator: SpatialValidator,
) -> None:
    result = validator.validate_resolution((10, 10))

    assert result.is_valid
    assert result.details["resolution"] == (10.0, 10.0)


@pytest.mark.parametrize(
    "resolution",
    [
        0,
        -10,
        float("inf"),
        (10, 0),
        (-10, 10),
        (10, 10, 10),
    ],
)
def test_validate_invalid_resolution(
    validator: SpatialValidator,
    resolution: float | tuple,
) -> None:
    result = validator.validate_resolution(resolution)

    assert not result.is_valid
    assert result.errors


def test_validate_undefined_resolution(
    validator: SpatialValidator,
) -> None:
    result = validator.validate_resolution(None)

    assert result.is_valid
    assert result.warnings
