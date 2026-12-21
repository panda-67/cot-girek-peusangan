from pprint import pprint

from pocut.core.config import ProjectConfig
from pocut.raster.grid_builder import CommonGridBuilder


def main() -> None:
    config = ProjectConfig.load()
    builder = CommonGridBuilder(config)

    grid = builder.save()
    pprint(grid)


if __name__ == "__main__":
    main()
