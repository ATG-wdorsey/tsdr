from __future__ import annotations

import json
import logging
import os
import stat
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tomli_w
from platformdirs import user_config_dir

logger = logging.getLogger(__name__)

# The app's notice for a save that failed (the status line); None: the log only (headless, before the app mounts).
_save_failed_hook: Callable[[Path, OSError], None] | None = None


def set_save_failed_hook(hook: Callable[[Path, OSError], None] | None) -> None:
    global _save_failed_hook
    _save_failed_hook = hook


def _save_failed(path: Path, error: OSError) -> None:
    logger.error("storage_save_failed path=%s error=%r", path, error)
    if _save_failed_hook is not None:
        _save_failed_hook(path, error)


def _write_atomic(path: Path, data: bytes) -> None:
    """`data` replaces the file whole or not at all (Q166, R67-1/O1): a temporary file beside it, flushed and synced,
    then renamed onto it. A failure leaves the old file as it was. A symlink is followed (it stays a link); the file
    keeps its permissions."""
    target = Path(os.path.realpath(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp, stat.S_IMODE(os.stat(target).st_mode))
        except FileNotFoundError:
            pass  # a new file: the umask's permissions
        os.replace(tmp, target)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _set_aside(path: Path, error: Exception) -> None:
    """A file that can't be read is renamed aside, so the next save doesn't write over what it held."""
    kept = path.with_name(f"{path.name}.unreadable-{time.strftime('%Y%m%d-%H%M%S')}")
    try:
        path.rename(kept)
    except OSError as e:
        logger.error("storage_unreadable_left path=%s error=%r rename_error=%r", path, error, e)
        return
    logger.error("storage_unreadable_kept path=%s kept=%s error=%r", path, kept, error)


def config_dir() -> Path:
    override = os.environ.get("TSDR_CONFIG_DIR")
    if override:
        return Path(override)
    return Path(user_config_dir("tsdr"))


def _decoded(path: Path, data: bytes, encoding: str = "utf-8") -> str:
    """`data` in `encoding`; saved in another encoding or damaged, what reads (a memory named
    in Latin-1 would otherwise take every other one with it, and the next save its file)."""
    try:
        return data.decode(encoding)
    except UnicodeDecodeError as e:
        logger.warning("storage_read_not_utf8 path=%s error=%r", path, e)
        return data.decode(encoding, errors="replace")


def load_toml(filename: str) -> dict[str, Any]:
    path = config_dir() / filename
    if not path.exists():
        return {}
    try:
        return tomllib.loads(_decoded(path, path.read_bytes()))
    except (OSError, tomllib.TOMLDecodeError) as e:
        logger.error("storage_load_failed path=%s error=%r", path, e)
        _set_aside(path, e)
        return {}


def save_toml(filename: str, data: dict[str, Any]) -> None:
    path = config_dir() / filename
    try:
        _write_atomic(path, tomli_w.dumps(data).encode("utf-8"))
    except OSError as e:
        _save_failed(path, e)


def read_text(filename: str) -> str:
    path = config_dir() / filename
    if not path.exists():
        return ""
    try:
        data = path.read_bytes()
    except OSError as e:
        logger.error("storage_read_failed path=%s error=%r", path, e)
        _set_aside(path, e)
        return ""
    return _decoded(path, data)


def write_text(filename: str, content: str) -> None:
    path = config_dir() / filename
    try:
        _write_atomic(path, content.encode("utf-8"))
    except OSError as e:
        _save_failed(path, e)


def list_files(subdir: str, suffix: str) -> list[Path]:
    """Return sorted files in config_dir()/subdir with the given suffix.

    `suffix` includes the dot (e.g. ".json"). Missing subdir: []; OSError
    is logged and [] returned.
    """
    path = config_dir() / subdir
    if not path.exists():
        return []
    try:
        return sorted(p for p in path.iterdir() if p.is_file() and p.suffix == suffix)
    except OSError as e:
        logger.error("storage_list_failed path=%s error=%r", path, e)
        return []


def load_json(relpath: str) -> Any:
    """Load a JSON file relative to config_dir().

    Missing file: None. OSError / JSONDecodeError are logged and None returned.
    `relpath` may be a nested path like "bandplans/usa.json".
    """
    path = config_dir() / relpath
    if not path.exists():
        return None
    try:
        data = path.read_bytes()
        # JSON may also be UTF-16 or UTF-32, or carry a BOM: its own detection says which.
        return json.loads(_decoded(path, data, json.detect_encoding(data)))
    except (OSError, json.JSONDecodeError) as e:
        logger.error("storage_load_failed path=%s error=%r", path, e)
        return None
