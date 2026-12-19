import pytest

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager


def test_get_registered_directory():
    config = ProjectConfig.load()
    paths = PathManager(config)

    result = paths.get("raw_movement")

    assert result == config.project_root / "data/raw/movement"


def test_unknown_directory_key():
    config = ProjectConfig.load()
    paths = PathManager(config)

    with pytest.raises(KeyError):
        paths.get("unknown_directory")


def test_create_directory(tmp_path):
    class TestConfig:
        project_root = tmp_path

    paths = PathManager(TestConfig())
    result = paths.create("raw_movement")

    assert result.is_dir()
    assert result == tmp_path / "data/raw/movement"


def test_create_all_directories(tmp_path):
    class TestConfig:
        project_root = tmp_path

    paths = PathManager(TestConfig())
    paths.create_all()

    for relative_path in paths.DIRECTORY_MAP.values():
        assert (tmp_path / relative_path).is_dir()
