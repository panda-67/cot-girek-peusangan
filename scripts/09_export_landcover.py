from pocut.core.config import ProjectConfig
from pocut.landcover.landcover_exporter import LandCoverExporter


def main() -> None:
    config = ProjectConfig.load()
    exporter = LandCoverExporter(config)
    result = exporter.export()

    print(result)


if __name__ == "__main__":
    main()
