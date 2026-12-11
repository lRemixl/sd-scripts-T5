"""Small framework-free helpers for persistent caption-policy caches."""
from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import time

logger = logging.getLogger(__name__)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def source_hash(sections):
    return digest({k: v for k, v in sections.items() if not k.startswith("__") and k not in ("tags_sparse", "nlp_brief")})

@contextmanager
def cache_lock(path):
    """Kernel-owned lock: no stale PID deletion and no unlocked-file race."""
    path = Path(str(path)+".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if path.stat().st_size == 0:
            handle.write(b"0")
            handle.flush()
        last_log = time.monotonic()
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                import errno
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic()-last_log >= 30:
                    logger.info("Waiting for caption policy cache lock: %s", path)
                    last_log = time.monotonic()
                time.sleep(.1)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
