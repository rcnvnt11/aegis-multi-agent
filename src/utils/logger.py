"""
Centralized logging system for Aegis Multi-Agent System.
Provides structured, per-agent logging with configurable handlers.
"""

import sys
import logging
import asyncio
from pathlib import Path
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from typing import Optional
from datetime import datetime


class LogFormatter(logging.Formatter):
    """Custom formatter with colored output for console and structured JSON for files."""

    COLORS = {
        "DEBUG": "\033[36m",    # Cyan
        "INFO": "\033[32m",     # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",    # Red
        "CRITICAL": "\033[35m", # Magenta
        "RESET": "\033[0m",
    }

    def __init__(
        self,
        fmt: str = "%(asctime)s | %(levelname)-8s | %(agent)-18s | %(message)s",
        datefmt: str = "%Y-%m-%d %H:%M:%S",
        use_colors: bool = True,
    ):
        super().__init__(fmt, datefmt)
        self.use_colors = use_colors

    def format(self, record: logging.LogRecord) -> str:
        # Add agent field if not present
        if not hasattr(record, "agent"):
            record.agent = "system"

        if self.use_colors:
            color = self.COLORS.get(record.levelname, self.COLORS["RESET"])
            reset = self.COLORS["RESET"]
            record.levelname = f"{color}{record.levelname}{reset}"

        return super().format(record)


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured file logging."""

    def format(self, record: logging.LogRecord) -> str:
        import json

        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "agent": getattr(record, "agent", "system"),
            "logger": record.name,
            "message": record.getMessage(),
        }

        if record.exc_info and record.exc_info[0] is not None:
            log_data["exception"] = self.formatException(record.exc_info)

        if hasattr(record, "task_id"):
            log_data["task_id"] = record.task_id

        return json.dumps(log_data)


def setup_logger(
    name: str = "aegis",
    log_level: int = logging.INFO,
    log_dir: Optional[Path] = None,
    console_output: bool = True,
    file_output: bool = True,
    max_file_size_mb: int = 10,
    backup_count: int = 5,
    use_json_files: bool = True,
) -> logging.Logger:
    """
    Set up and configure the application logger.

    Args:
        name: Logger name.
        log_level: Minimum logging level.
        log_dir: Directory for log files.
        console_output: Whether to log to console.
        file_output: Whether to log to file.
        max_file_size_mb: Maximum size of each log file in MB.
        backup_count: Number of backup log files to keep.
        use_json_files: Whether to use JSON formatting for file logs.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    # Console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_formatter = LogFormatter(use_colors=sys.stdout.isatty())
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

    # File handler
    if file_output and log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

        if use_json_files:
            file_formatter = JsonFormatter()
            log_file = log_dir / f"aegis_{datetime.now().strftime('%Y%m%d')}.log"
        else:
            file_formatter = LogFormatter(use_colors=False)
            log_file = log_dir / "aegis.log"

        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_file_size_mb * 1024 * 1024,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


class AgentLogger:
    """
    Logger wrapper that automatically attaches agent context to all log records.
    Used by individual agents to ensure their logs are properly attributed.
    """

    def __init__(self, agent_name: str, base_logger: Optional[logging.Logger] = None):
        """
        Initialize the agent logger.

        Args:
            agent_name: Name of the agent (used in log records).
            base_logger: Base logger to wrap. Creates new one if None.
        """
        self.agent_name = agent_name
        self._logger = base_logger or logging.getLogger(f"aegis.{agent_name}")

    def _make_record(self, level: int, msg: str, **kwargs) -> None:
        """Create and emit a log record with agent context."""
        extra = {"agent": self.agent_name, **kwargs}
        self._logger.log(level, msg, extra=extra)

    def debug(self, msg: str, **kwargs) -> None:
        """Log a debug message."""
        self._make_record(logging.DEBUG, msg, **kwargs)

    def info(self, msg: str, **kwargs) -> None:
        """Log an info message."""
        self._make_record(logging.INFO, msg, **kwargs)

    def warning(self, msg: str, **kwargs) -> None:
        """Log a warning message."""
        self._make_record(logging.WARNING, msg, **kwargs)

    def error(self, msg: str, **kwargs) -> None:
        """Log an error message."""
        self._make_record(logging.ERROR, msg, **kwargs)

    def critical(self, msg: str, **kwargs) -> None:
        """Log a critical message."""
        self._make_record(logging.CRITICAL, msg, **kwargs)

    def exception(self, msg: str, **kwargs) -> None:
        """Log an exception with traceback."""
        self._make_record(logging.ERROR, msg, **kwargs)
        self._logger.exception(f"[{self.agent_name}] {msg}")

    def task_log(self, level: int, task_id: str, msg: str, **kwargs) -> None:
        """
        Log a message with task context.

        Args:
            level: Logging level.
            task_id: Unique task identifier.
            msg: Log message.
            **kwargs: Additional fields.
        """
        extra = {"agent": self.agent_name, "task_id": task_id, **kwargs}
        self._logger.log(level, f"[{task_id}] {msg}", extra=extra)
