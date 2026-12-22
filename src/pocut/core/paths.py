from pathlib import Path
from typing import ClassVar

from pocut.core.config import ProjectConfig


class PathManager:
    """Centralized directory management for Pocut."""

    DIRECTORY_MAP: ClassVar[dict[str, str]] = {
        "raw": "data/raw",
        "raw_dem": "data/raw/dem",
        "raw_movement": "data/raw/movement",
        "raw_boundaries": "data/raw/boundaries",
        "raw_water": "data/raw/water",
        "processed_water": "data/processed/water",
        "interim": "data/interim",
        "processed": "data/processed",
        "predictors": "data/processed/predictors",
        "alignment": "data/processed/alignment",
        "outputs": "data/outputs",
        "output_predictors": "data/outputs/predictors",
        "resistance": "data/outputs/resistance",
        "connectivity": "data/outputs/connectivity",
        "connectivity_west": "data/outputs/connectivity/west",
        "connectivity_east": "data/outputs/connectivity/east",
        "bottlenecks": "data/outputs/bottlenecks",
        "reports": "data/outputs/reports",
        "credentials": "credentials",
        "logs": "logs",
    }

    def __init__(self, config: ProjectConfig) -> None:
        self.project_root = config.project_root

    def get(self, key: str) -> Path:
        """Return a project directory by its registered key."""
        if key not in self.DIRECTORY_MAP:
            raise KeyError(f"Unknown directory key: {key}")

        return self.project_root / self.DIRECTORY_MAP[key]

    def create(self, key: str) -> Path:
        """Create and return a registered directory."""
        path = self.get(key)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def create_all(self) -> None:
        """Create all registered project directories."""
        for key in self.DIRECTORY_MAP:
            self.create(key)
