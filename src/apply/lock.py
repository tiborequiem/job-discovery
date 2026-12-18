"""Cross-process non-blocking file lock to prevent overlapping pipeline/apply runs."""

from __future__ import annotations

import errno
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


@contextmanager
def pipeline_lock(lock_path: Path = Path("data/.pipeline.lock")) -> Iterator[bool]:
    """Acquire a non-blocking exclusive flock on `lock_path`.

    Yields True if the lock was acquired, or False if another run already holds it.
    Falls back cleanly on non-POSIX platforms where `fcntl` is unavailable.
    """
    if fcntl is None:  # pragma: no cover - non-POSIX fallback
        yield True
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    acquired = False
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN}:
                logger.info("Another job-discovery run holds lock %s; skipping overlap.", lock_path)
                yield False
                return
            raise

        yield True
    finally:
        if acquired:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()
