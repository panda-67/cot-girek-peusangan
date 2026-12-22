from pocut.core.config import ProjectConfig
from pocut.water.water_feature_processor import WaterFeatureProcessor


def main() -> None:
    config = ProjectConfig.load()
    processor = WaterFeatureProcessor(config)
    result = processor.run()

    print(result)


if __name__ == "__main__":
    main()
