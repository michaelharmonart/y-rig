"""Publishing locks for shared animation export directories."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


LOCK_NAME = ".publish.lock"


@contextmanager
def publish_lock(
    export_directory: Path,
) -> Iterator[None]:
    """Prevent simultaneous publishes into one directory."""

    export_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    lock_path = export_directory / LOCK_NAME

    try:
        lock_path.mkdir()

    except FileExistsError as error:
        raise RuntimeError(
            "Another animation publish is already in progress "
            f"for this directory:\n{export_directory}"
        ) from error

    try:
        yield

    finally:
        lock_path.rmdir()