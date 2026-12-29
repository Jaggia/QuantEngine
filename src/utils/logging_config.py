import datetime
import logging
import sys
from pathlib import Path


_FMT = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


class UnbufferedStreamHandler(logging.StreamHandler):
    """StreamHandler that flushes after every emit — critical for real-time log visibility."""

    def emit(self, record):
        super().emit(record)
        self.flush()


def setup_logging(level: int = logging.INFO, log_dir: str | None = None) -> None:
    """Configure root logger.

    Parameters
    ----------
    level : logging level (default INFO)
    log_dir : if given, also write to a daily log file at
              <log_dir>/YYYY-MM-DD.log (appended across restarts).
    """
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        stdout_handler = UnbufferedStreamHandler(sys.stdout)
        stdout_handler.setFormatter(_FMT)
        root.addHandler(stdout_handler)

    if log_dir is not None:
        today = datetime.date.today().strftime("%Y-%m-%d")
        daily_dir = Path(log_dir) / today
        daily_dir.mkdir(parents=True, exist_ok=True)

        log_path = daily_dir / f"{today}.log"

        file_handler = logging.FileHandler(
            log_path, mode="a", encoding="utf-8", delay=True
        )

        _orig_emit = file_handler.emit

        def _flushing_emit(record):
            _orig_emit(record)
            file_handler.flush()

        file_handler.emit = _flushing_emit
        file_handler.setFormatter(_FMT)

        if not any(
            isinstance(h, logging.FileHandler)
            and h.baseFilename == str(log_path.resolve())
            for h in root.handlers
        ):
            root.addHandler(file_handler)
            logging.getLogger(__name__).info("Logging to %s", log_path)
