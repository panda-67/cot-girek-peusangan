import json

from pocut.core.config import ProjectConfig
from pocut.terrain.dem_exporter import DEMExporter


def main() -> None:
    config = ProjectConfig.load()
    result = DEMExporter(config).run()

    print(json.dumps(result, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
