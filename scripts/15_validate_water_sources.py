from pocut.core.config import ProjectConfig
from pocut.core.logger import PocutLogger
from pocut.core.paths import PathManager
from pocut.validation.water_validator import WaterValidator


def main() -> None:
    """Run RBI BIG water source validation."""

    config = ProjectConfig.load()
    paths = PathManager(config)

    logger = PocutLogger.get_logger(
        log_dir=paths.get("logs"),
    )

    validator = WaterValidator(
        config=config,
        logger=logger,
    )

    report = validator.validate()

    logger.info(
        "Water validation summary: %s",
        report["summary"],
    )


if __name__ == "__main__":
    main()
