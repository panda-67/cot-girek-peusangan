import json

import pytest

from pocut.core.config import ProjectConfig


def test_load_project_config():
    config = ProjectConfig.load()

    assert config.spatial["crs"] == "EPSG:32647"
    assert config.spatial["nodata"] == -9999
    assert "west" in config.scenarios
    assert "east" in config.scenarios


def test_missing_configuration_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        ProjectConfig.load(tmp_path)


def test_invalid_crs(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()

    config = {
        "project": {},
        "gee": {},
        "dem": {
            "primary": {
                "name": "DEMNAS",
                "provider": "mnanda",
                "asset_id": "users/nandadata02/DEMNAS-ACEH",
            },
            "fallback": {
                "name": "Copernicus DEM GLO-30",
                "provider": "Copernicus",
                "asset_id": "COPERNICUS/DEM/GLO30",
                "band": "DEM",
            },
            "fallback_enabled": True,
        },
        "landcover": {},
        "spatial": {
            "crs": "EPSG:4326",
            "resolution": None,
            "nodata": -9999,
        },
        "scenarios": {},
        "predictors": {},
        "water_features": {},
        "movement_data": {},
    }

    config_path = config_dir / "project.json"
    config_path.write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="EPSG:32647"):
        ProjectConfig.load(tmp_path)


def test_resolve_project_path():
    config = ProjectConfig.load()

    result = config.resolve_path("data/raw/movement")

    assert result == config.project_root / "data/raw/movement"
