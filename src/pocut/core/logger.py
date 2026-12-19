import logging
from pathlib import Path
from typing import ClassVar


class PocutLogger:
    """Configure application-wide logging."""

    LOGGER_NAME: ClassVar[str] = "pocut"
    LOG_FILENAME: ClassVar[str] = "pocut.log"
    LOG_FORMAT: ClassVar[str] = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    DATE_FORMAT: ClassVar[str] = "%Y-%m-%d %H:%M:%S"

    @classmethod
    def get_logger(
        cls,
        log_dir: Path,
        level: int = logging.INFO,
    ) -> logging.Logger:
        log_dir.mkdir(parents=True, exist_ok=True)

        logger = logging.getLogger(cls.LOGGER_NAME)
        logger.setLevel(level)
        logger.propagate = False

        if logger.handlers:
            return logger

        formatter = logging.Formatter(
            fmt=cls.LOG_FORMAT,
            datefmt=cls.DATE_FORMAT,
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        file_handler = logging.FileHandler(
            log_dir / cls.LOG_FILENAME,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

        return logger
