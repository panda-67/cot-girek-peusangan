import warnings

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon

from pocut.validation.vector_validator import VectorValidator


@pytest.fixture
def validator() -> VectorValidator:
    return VectorValidator()


def create_vector(
    path,
    geometries=None,
    crs="EPSG:32647",
):
    """Create a synthetic GeoPackage for testing."""

    if geometries is None:
        geometries = [
            Point(300000, 600000),
            Point(300100, 600100),
        ]

    gdf = gpd.GeoDataFrame(
        {"id": range(1, len(geometries) + 1)},
        geometry=geometries,
        crs=crs,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="'crs' was not provided.*",
            category=UserWarning,
        )

        gdf.to_file(
            path,
            driver="GPKG",
        )

    return path


def test_inspect_valid_vector(tmp_path, validator):
    vector_path = create_vector(tmp_path / "valid.gpkg")

    metadata, result = validator.inspect(vector_path)

    assert metadata is not None
    assert result.is_valid
    assert not result.errors

    assert metadata.crs == "EPSG:32647"
    assert metadata.feature_count == 2
    assert metadata.geometry_types == ("Point",)
    assert metadata.null_geometry_count == 0
    assert metadata.empty_geometry_count == 0
    assert metadata.invalid_geometry_count == 0


def test_inspect_missing_vector(tmp_path, validator):
    metadata, result = validator.inspect(tmp_path / "missing.gpkg")

    assert metadata is None
    assert not result.is_valid
    assert result.errors


def test_inspect_vector_without_crs(tmp_path, validator):
    vector_path = create_vector(
        tmp_path / "no_crs.gpkg",
        crs=None,
    )

    metadata, result = validator.inspect(vector_path)

    assert metadata is not None
    assert not result.is_valid
    assert any("CRS is undefined" in error for error in result.errors)


def test_inspect_vector_with_different_crs(
    tmp_path,
    validator,
):
    vector_path = create_vector(
        tmp_path / "different_crs.gpkg",
        crs="EPSG:4326",
    )

    metadata, result = validator.inspect(vector_path)

    assert metadata is not None
    assert result.is_valid
    assert result.warnings
    assert metadata.crs == "EPSG:4326"


def test_inspect_vector_with_multiple_geometry_types(
    tmp_path,
    validator,
):
    vector_path = create_vector(
        tmp_path / "multiple_types.gpkg",
        geometries=[
            Point(300000, 600000),
            LineString(
                [
                    (300000, 600000),
                    (300100, 600100),
                ]
            ),
        ],
    )

    metadata, result = validator.inspect(vector_path)

    assert metadata is not None
    assert result.is_valid
    assert metadata.geometry_types == (
        "LineString",
        "Point",
    )


def test_inspect_vector_with_empty_geometry(
    tmp_path,
    validator,
):
    vector_path = create_vector(
        tmp_path / "empty_geometry.gpkg",
        geometries=[
            Point(300000, 600000),
            Point(),
        ],
    )

    metadata, result = validator.inspect(vector_path)

    assert metadata is not None
    assert result.is_valid
    assert metadata.empty_geometry_count == 1
    assert any("empty geometry" in warning for warning in result.warnings)


def test_inspect_vector_with_invalid_geometry(
    tmp_path,
    validator,
):
    invalid_polygon = Polygon(
        [
            (0, 0),
            (2, 2),
            (0, 2),
            (2, 0),
            (0, 0),
        ]
    )

    vector_path = create_vector(
        tmp_path / "invalid_geometry.gpkg",
        geometries=[invalid_polygon],
    )

    metadata, result = validator.inspect(vector_path)

    assert metadata is not None
    assert result.is_valid
    assert metadata.invalid_geometry_count == 1
    assert any("invalid geometry" in warning for warning in result.warnings)


def test_validate_expected_geometry_types(
    tmp_path,
    validator,
):
    vector_path = create_vector(tmp_path / "points.gpkg")

    result = validator.validate_vector(
        vector_path,
        expected_geometry_types={"Point"},
    )

    assert result.is_valid


def test_validate_unexpected_geometry_types(
    tmp_path,
    validator,
):
    vector_path = create_vector(
        tmp_path / "lines.gpkg",
        geometries=[
            LineString(
                [
                    (300000, 600000),
                    (300100, 600100),
                ]
            )
        ],
    )

    result = validator.validate_vector(
        vector_path,
        expected_geometry_types={"Point"},
    )

    assert not result.is_valid
    assert any("Unexpected geometry types" in error for error in result.errors)


def test_inspect_empty_vector(tmp_path, validator):
    vector_path = create_vector(
        tmp_path / "empty.gpkg",
        geometries=[],
    )

    metadata, result = validator.inspect(vector_path)

    assert metadata is not None
    assert metadata.feature_count == 0
    assert result.is_valid
    assert any("contains no features" in warning for warning in result.warnings)
