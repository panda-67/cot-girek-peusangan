from pocut.core.config import ProjectConfig
from pocut.core.logger import PocutLogger
from pocut.core.paths import PathManager
from pocut.landcover.landcover_symbology import LandCoverSymbology


def main() -> None:
    config = ProjectConfig.load()
    paths = PathManager(config)

    logger = PocutLogger.get_logger(
        log_dir=paths.get("logs"),
    )

    symbology = LandCoverSymbology(config)

    try:
        output_path = symbology.generate()
    except (OSError, ValueError) as exc:
        logger.error("Land-cover symbology generation failed: %s", exc)
        raise SystemExit(1) from exc

    logger.info("Land-cover symbology generated successfully.")
    logger.info("QML output: %s", output_path)


if __name__ == "__main__":
    main()
