"""Download configured water-feature datasets."""

from pocut.core.config import ProjectConfig
from pocut.core.logger import PocutLogger
from pocut.core.paths import PathManager
from pocut.water.water_source_downloader import WaterSourceDownloader


def main() -> None:
    """Run the water-source download workflow."""
    config = ProjectConfig.load()
    paths = PathManager(config)

    logger = PocutLogger.get_logger(
        log_dir=paths.get("logs"),
    )

    downloader = WaterSourceDownloader(
        config=config,
        logger=logger,
    )

    result = downloader.run()
    summary = result["download"]["summary"]

    logger.info("Water-source download completed.")
    logger.info("Summary: %s", summary)
    logger.info("Metadata report: %s", result["report_path"])


if __name__ == "__main__":
    main()
