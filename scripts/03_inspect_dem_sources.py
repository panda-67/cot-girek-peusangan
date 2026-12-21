"""Inspect configured DEM sources."""

from pprint import pprint

from pocut.core.config import ProjectConfig
from pocut.terrain.dem_source_inspector import DEMSourceInspector


def main() -> None:
    config = ProjectConfig.load()

    inspector = DEMSourceInspector(config)
    result = inspector.run()

    pprint(result, sort_dicts=False)


if __name__ == "__main__":
    main()
