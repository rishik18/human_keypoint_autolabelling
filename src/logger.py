"""Logging utilities.  Error logs are always saved; info logs are optional."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from loguru import logger as _loguru


def setup_logger(
    output_dir: str | Path,
    verbose: bool = False,
    log_name: str | None = None,
) -> _loguru.__class__:
    """Configure loguru and return the logger instance.

    Parameters
    ----------
    output_dir : path
        Directory where log files are written.
    verbose : bool
        If True an INFO-level log file is also created.
    log_name : str, optional
        Base name for log files.  Defaults to a timestamp.
    """
    output_dir = Path(output_dir)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    tag = log_name or datetime.now().strftime("%Y%m%d_%H%M%S")

    # Remove default stderr handler added by loguru
    _loguru.remove()

    # Always: error log
    _loguru.add(
        str(log_dir / f"error_{tag}.log"),
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
        rotation="10 MB",
    )

    if verbose:
        # Optional: info log
        _loguru.add(
            str(log_dir / f"info_{tag}.log"),
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
            rotation="10 MB",
        )
        # Also echo INFO+ to stderr when verbose
        _loguru.add(sys.stderr, level="INFO",
                    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")
    else:
        # Only show warnings+ on stderr
        _loguru.add(sys.stderr, level="WARNING",
                    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

    return _loguru
