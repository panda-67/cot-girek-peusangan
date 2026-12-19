import logging

from pocut.core.logger import PocutLogger


def test_logger_creates_log_file(tmp_path):
    logger = PocutLogger.get_logger(tmp_path)

    logger.info("Pocut test message.")

    log_file = tmp_path / "pocut.log"

    assert log_file.is_file()

    for handler in logger.handlers:
        handler.flush()

    assert "Pocut test message." in log_file.read_text(encoding="utf-8")


def test_logger_level(tmp_path):
    logger = PocutLogger.get_logger(
        tmp_path,
        level=logging.DEBUG,
    )

    assert logger.level == logging.DEBUG
