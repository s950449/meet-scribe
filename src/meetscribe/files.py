"""Look at paths without taking "cannot be examined" for "does not exist".

Since Python 3.14, Path.exists() and its relatives answer False when permission is denied;
before, they raised PermissionError. os.path answers False in every version.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from meetscribe.errors import MeetscribeError


def exists(path: Path, *, follow_symlinks: bool = True) -> bool:
    return _stat(path, follow_symlinks) is not None


def is_file(path: Path) -> bool:
    found = _stat(path)
    return found is not None and stat.S_ISREG(found.st_mode)


def is_dir(path: Path) -> bool:
    found = _stat(path)
    return found is not None and stat.S_ISDIR(found.st_mode)


def _stat(path: Path, follow_symlinks: bool = True) -> os.stat_result | None:
    try:
        return os.stat(path, follow_symlinks=follow_symlinks)
    except (FileNotFoundError, NotADirectoryError, ValueError):  # ValueError: a null character.
        return None
    except OSError as exc:
        raise MeetscribeError(f"Cannot access {path}: {exc.strerror}") from exc
