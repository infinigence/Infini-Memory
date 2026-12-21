"""Standard stdout and Beijing-time file logs."""

import logging
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


class ColoredFormatter(logging.Formatter):
    """Color terminal severity only."""

    def format(self, record: logging.LogRecord) -> str:
        value = super().format(record)
        color = {
            logging.DEBUG: "\033[36m",
            logging.WARNING: "\033[33m",
            logging.ERROR: "\033[31m",
            logging.CRITICAL: "\033[31m",
        }.get(record.levelno, "")
        return color + value + ("\033[0m" if color else "")


def configure_logging(directory: Path, level: str = "INFO") -> None:
    """Create a new log file for each invocation without leaking handlers."""
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("multimodal_memory")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(level.upper())
    logger.propagate = False
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    output = logging.StreamHandler(sys.stdout)
    output.setFormatter(ColoredFormatter("%(asctime)s %(levelname)s %(message)s"))
    file = logging.FileHandler(
        directory / f"multimodal_memory_{stamp}.log", encoding="utf-8"
    )
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(output)
    logger.addHandler(file)
