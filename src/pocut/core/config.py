import json
from pathlib import Path
from typing import Any, ClassVar


class ProjectConfig:
    """Load and validate the Pocut project configuration."""

    CONFIG_RELATIVE_PATH: ClassVar[Path] = Path("config/project.json")
    REQUIRED_SECTIONS: ClassVar[tuple[str, ...]] = (
        "project",
        "gee",
        "dem",
        "landcover",
        "spatial",
        "scenarios",
        "predictors",
        "water_features",
        "movement_data",
    )

    def __init__(
        self,
        config: dict[str, Any],
        project_root: Path,
    ) -> None:
        self._config = config
        self.project_root = project_root.resolve()
        self._validate()

    @classmethod
    def load(
        cls,
        project_root: Path | str | None = None,
    ) -> "ProjectConfig":
        if project_root is None:
            root = Path(__file__).resolve().parents[3]
        else:
            root = Path(project_root).expanduser().resolve()

        config_path = root / cls.CONFIG_RELATIVE_PATH

        if not config_path.is_file():
            raise FileNotFoundError(f"Project configuration not found: {config_path}")

        with config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        if not isinstance(config, dict):
            raise TypeError("Project configuration must contain a JSON object.")

        return cls(config=config, project_root=root)

    def _validate(self) -> None:
        missing = [
            section for section in self.REQUIRED_SECTIONS if section not in self._config
        ]

        if missing:
            raise ValueError(f"Missing configuration sections: {missing}")

        spatial = self._config["spatial"]

        if spatial.get("crs") != "EPSG:32647":
            raise ValueError("Pocut working CRS must be EPSG:32647.")

        if spatial.get("nodata") is None:
            raise ValueError("Spatial NoData value must be defined.")

        resolution = spatial.get("resolution")

        if resolution is not None and resolution <= 0:
            raise ValueError("Raster resolution must be positive or null.")

    @property
    def data(self) -> dict[str, Any]:
        """Return the complete configuration dictionary."""
        return self._config.copy()

    @property
    def project(self) -> dict[str, Any]:
        return self._config["project"]

    @property
    def gee(self) -> dict[str, Any]:
        return self._config["gee"]

    @property
    def dem(self) -> dict[str, Any]:
        return self._config["dem"]

    @property
    def landcover(self) -> dict[str, Any]:
        return self._config["landcover"]

    @property
    def spatial(self) -> dict[str, Any]:
        return self._config["spatial"]

    @property
    def scenarios(self) -> dict[str, Any]:
        return self._config["scenarios"]

    @property
    def predictors(self) -> dict[str, Any]:
        return self._config["predictors"]

    @property
    def water_features(self) -> dict[str, Any]:
        return self._config["water_features"]

    @property
    def movement_data(self) -> dict[str, Any]:
        return self._config["movement_data"]

    def resolve_path(self, relative_path: str | Path) -> Path:
        """Resolve a project-relative path."""
        path = Path(relative_path).expanduser()

        if path.is_absolute():
            return path.resolve()

        return (self.project_root / path).resolve()
