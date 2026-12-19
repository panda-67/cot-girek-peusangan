import pytest

from pocut.core.spatial import SpatialConfig


def test_default_spatial_config():
    config = SpatialConfig()

    assert config.crs == "EPSG:32647"
    assert config.resolution is None
    assert config.nodata == -9999.0


def test_spatial_config_from_project():
    config = SpatialConfig.from_project_config(
        {
            "crs": "EPSG:32647",
            "resolution": 10,
            "nodata": -9999,
        }
    )

    assert config.resolution == 10


def test_reject_invalid_crs():
    with pytest.raises(ValueError):
        SpatialConfig(crs="EPSG:4326")


def test_reject_invalid_resolution():
    with pytest.raises(ValueError):
        SpatialConfig(resolution=0)
