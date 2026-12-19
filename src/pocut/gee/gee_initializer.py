"""Earth Engine initialization utilities."""

from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from pocut.core.config import ProjectConfig


class GEEInitializer:
    """Initialize and provide an authenticated Google Earth Engine session."""

    PROJECT_ID_KEY: ClassVar[str] = "project_id"

    def __init__(self, config: "ProjectConfig") -> None:
        self.config = config
        self.project_id = self._get_project_id()
        self._ee: Any | None = None

    def _get_project_id(self) -> str:
        """Retrieve and validate the Earth Engine project ID."""
        project_id = self.config.gee.get(self.PROJECT_ID_KEY)

        if not isinstance(project_id, str) or not project_id.strip():
            raise ValueError(
                "A valid GEE project_id must be defined in config/project.json."
            )

        return project_id.strip()

    def initialize(self) -> Any:
        """Initialize Earth Engine and return the ee module."""
        if self._ee is not None:
            return self._ee

        try:
            import ee
        except ImportError as exc:
            raise ImportError(
                "Earth Engine Python API is not installed. "
                "Install it using: pip install earthengine-api"
            ) from exc

        ee.Initialize(project=self.project_id)

        self._ee = ee
        return self._ee

    @property
    def ee(self) -> Any:
        """Return the initialized Earth Engine module."""
        if self._ee is None:
            raise RuntimeError(
                "Earth Engine has not been initialized. Call initialize() first."
            )

        return self._ee
