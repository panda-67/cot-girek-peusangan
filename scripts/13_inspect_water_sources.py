"""Inspect configured BIG water-feature sources."""

from pocut.core.config import ProjectConfig
from pocut.core.logger import PocutLogger
from pocut.core.paths import PathManager
from pocut.water.water_source_inspector import WaterSourceInspector


def main() -> None:
    """Run water-feature source inspection."""
    config = ProjectConfig.load()

    paths = PathManager(config)
    logger = PocutLogger.get_logger(log_dir=paths.get("logs"))

    inspector = WaterSourceInspector(
        config=config,
        logger=logger,
    )

    result = inspector.run()

    logger.info(
        "Water source inspection completed. Report: %s",
        result["report_path"],
    )

    summary = result["inspection"]["summary"]

    logger.info(
        "Sources: %s configured, %s inspected, %s failed.",
        summary["configured_sources"],
        summary["successful_sources"],
        summary["failed_sources"],
    )


if __name__ == "__main__":
    main()
