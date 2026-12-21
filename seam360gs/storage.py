"""Publish completed files without overwriting existing runs."""
from contextlib import contextmanager
from pathlib import Path
import os
import tempfile


@contextmanager
def atomic_output(path, *, binary=False):
    options = {} if binary else {"encoding": "utf8"}
    stream = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".seam360-", mode="wb" if binary else "w",
        delete=False, **options
    )
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        # A same-directory link publishes the full file or fails if it exists.
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
