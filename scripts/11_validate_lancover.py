from pocut.core.config import ProjectConfig
from pocut.core.logger import PocutLogger
from pocut.core.paths import PathManager
from pocut.validation.landcover_validator import LandCoverValidator


def main() -> None:
    config = ProjectConfig.load()
    paths = PathManager(config)

    logger = PocutLogger.get_logger(
        log_dir=paths.get("logs"),
    )

    validator = LandCoverValidator(config)
    result = validator.validate()

    for warning in result.warnings:
        logger.warning(warning)

    for error in result.errors:
        logger.error(error)

    if result.is_valid:
        logger.info("Land-cover validation passed.")
    else:
        logger.error("Land-cover validation failed.")
        raise SystemExit(1)

    logger.info(
        "Validation report: %s",
        validator.report_path,
    )


if __name__ == "__main__":
    main()
