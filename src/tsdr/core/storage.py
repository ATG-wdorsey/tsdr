from __future__ import annotations

import contextlib
import json
import logging
import os
import stat
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tomli_w
from platformdirs import user_config_dir

logger = logging.getLogger(__name__)

# What the user must be told about tsdr's files (a file read badly, a save refused or failed): handed to the app's hook
# (the status line and the console), held while there is none (before the app mounts, after it unmounts; `__main__`
# prints what is still held after the TUI closes). Q166, Q170.
_notices: list[str] = []
_NOTICES_HELD_MAX = (
    50  # held without a screen (headless, after exit): the first ones, then a count (R69-3)
)
_notices_dropped = 0
_notice_hook: Callable[[str], bool] | None = (
    None  # False: it couldn't take the notice (the app closing: R69-13)
)
_notice_lock = threading.Lock()  # a thread's notice while the app mounts (L69-2)
_unshown: list[str] = []  # taken by the hook, not yet shown: printed at exit if never shown (R71-3)
_failing: set[Path] = set()  # files whose last save failed: one notice until one succeeds (R69-3)
_protected: set[Path] = set()  # files read badly this session: no save writes over them
_copied: set[Path] = set()  # files a copy was kept of this session
_refused: set[Path] = set()  # protected files whose refused save was shown


def set_notice_hook(hook: Callable[[str], bool] | None) -> None:
    global _notice_hook
    with _notice_lock:
        _notice_hook = hook
        held = _take() if hook is not None else []
    for text in held:
        _notice(text)


def take_notices() -> list[str]:
    """What the user hasn't been shown: the notices held, and those the app took but never showed (R71-3)."""
    with _notice_lock:
        return _take()


def _take() -> list[str]:
    global _notices_dropped
    held = [*_unshown, *_notices]
    if _notices_dropped:
        held.append(f"... and {_notices_dropped} more (see tsdr.log)")
    _unshown.clear()
    _notices.clear()
    _notices_dropped = 0
    return held


def notice(text: str) -> None:
    """Tell the user something about tsdr's files (held until the app can show it)."""
    _notice(text)


def notice_shown(text: str) -> None:
    """The app has shown `text` (its handler, after the hook's message: R71-3)."""
    with _notice_lock, contextlib.suppress(ValueError):
        _unshown.remove(text)


def _notice(text: str) -> None:
    global _notices_dropped
    with _notice_lock:
        hook = _notice_hook
        # held until the app shows it: a message taken as the app closes never is (R71-3)
        if hook is not None:
            _unshown.append(text)
    if hook is not None:
        if hook(text) is not False:
            return
        with _notice_lock, contextlib.suppress(ValueError):
            _unshown.remove(text)
    with _notice_lock:
        if len(_notices) < _NOTICES_HELD_MAX:
            _notices.append(text)
        else:
            _notices_dropped += 1


def _save_failed(path: Path, error: OSError) -> None:
    logger.error("storage_save_failed path=%s error=%r", path, error)
    if path not in _failing:  # a flush that keeps failing says so once (R69-3)
        _failing.add(path)
        _notice(f"Not saved: {path.name} ({error.strerror or error})")


def _saved(path: Path) -> None:
    _failing.discard(path)


def _real(path: Path) -> Path:
    """`path` with its links resolved, for keys and names: a part whose lookup fails is left as it is."""
    return Path(os.path.realpath(path))


def _resolved(path: Path) -> Path:
    """`path` with its links resolved, for a write or a move: only a missing part is passed over (a new file). Any other
    error raises, so a link whose lookup failed is never taken for a file and replaced (R71-1's class)."""
    return Path(os.path.realpath(path, strict=os.path.ALLOW_MISSING))


def _keys(path: Path) -> set[Path]:
    """A protection is kept under the path as given and as resolved: it never rests on one resolution (R71-1's
    class)."""
    return {Path(os.path.abspath(path)), _real(path)}


def _protect(path: Path, text: str) -> None:
    keys = _keys(path)
    told = not keys.isdisjoint(_protected)
    _protected.update(keys)
    if not told:
        _notice(text)


def _refused_save(path: Path) -> bool:
    """A file read badly this session isn't saved over (Q170: R68-2, L4)."""
    keys = _keys(path)
    if keys.isdisjoint(_protected):
        return False
    logger.warning("storage_save_refused path=%s", path)
    if keys.isdisjoint(_refused):
        _refused.update(keys)
        _notice(f"Not saved: {path.name}: it couldn't be read at the start, and is kept as it was")
    return True


def _write_atomic(path: Path, data: bytes) -> None:
    """`data` replaces the file whole or not at all (Q166, R67-1/O1): a temporary file beside it, flushed and synced,
    then renamed onto it. A failure leaves the old file as it was. A symlink is followed (it stays a link). The
    temporary file is made private (`mkstemp`: 0600, a name of its own) and takes the file's mode before any data is
    written (R68-5); a new file stays 0600."""
    target = _resolved(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            try:
                os.fchmod(f.fileno(), stat.S_IMODE(os.stat(target).st_mode))
            except FileNotFoundError:
                pass
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _reserve(target: Path) -> tuple[Path, int]:
    """A free name beside `target` for a kept file, made exclusively (0600) and opened for writing: a second one in
    the same second takes the next (R68-3), and nothing else is ever replaced by it, even when a lookup fails (R71-1).
    """
    base = f"{target.name}.unreadable-{time.strftime('%Y%m%d-%H%M%S')}"
    kept, n = target.with_name(base), 2
    while True:
        try:
            return kept, os.open(kept, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            kept, n = target.with_name(f"{base}-{n}"), n + 1


def _set_aside(path: Path, error: Exception) -> None:
    """A file that can't be parsed is renamed aside (a symlink's target, so the link then points at the fresh file:
    R68-4), and the next save writes a fresh one. One that can't be renamed is protected for the session (L4)."""
    kept: Path | None = None
    try:
        target = _resolved(path)
        kept, fd = _reserve(target)
        os.close(fd)
        os.replace(target, kept)  # onto its own placeholder only
    except OSError as e:
        if kept is not None:
            kept.unlink(missing_ok=True)
        logger.error("storage_unreadable_left path=%s error=%r rename_error=%r", path, error, e)
        _protect(
            path, f"{path.name} couldn't be read ({error}); it won't be saved over this session"
        )
        return
    logger.error("storage_unreadable_kept path=%s kept=%s error=%r", path, kept, error)
    _notice(f"{path.name} couldn't be read: kept as {_shown(kept)}, and tsdr goes on without it")


def _shown(kept: Path) -> str:
    """A kept file's name, or its full path when it isn't in the config folder (a symlink's target: R69-6)."""
    return kept.name if kept.parent == _real(config_dir()) else str(kept)


def keep_copy(filename: str, why: str) -> None:
    """Part of a file couldn't be used (a wrong shape, a bad entry or value, a setting this version doesn't know:
    Q170): the file as it was is copied aside, once a session, before a save writes the rest over it. Each reason is
    shown (R69-10)."""
    target = _real(config_dir() / filename)
    if target in _copied:
        kept_as = (
            "it won't be saved over this session"
            if target in _protected
            else "its copy as it was is kept"
        )
        _notice(f"{filename}: {why} ({kept_as})")
        return
    kept: Path | None = None
    try:
        try:
            with open(target, "rb") as src:  # the read decides, not a lookup that can fail (R71-1)
                data = src.read()
                mode = stat.S_IMODE(os.fstat(src.fileno()).st_mode)
        except FileNotFoundError:
            return  # no file: nothing to keep, nothing a save could write over
        # made private, then given the file's mode: never more readable than the file (R69-7)
        kept, fd = _reserve(target)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            os.fchmod(f.fileno(), mode)
    except OSError as e:
        _copied.add(target)
        if kept is not None:
            kept.unlink(missing_ok=True)  # a copy cut short isn't one (R70-5)
        logger.error("storage_copy_failed path=%s why=%s error=%r", target, why, e)
        _protect(
            config_dir() / filename,
            f"{filename}: {why}; no copy could be kept, so it won't be saved over this session",
        )
        return
    _copied.add(target)
    logger.warning("storage_partly_unreadable path=%s kept=%s why=%s", target, kept, why)
    _notice(f"{filename}: {why}; the file as it was is kept as {_shown(kept)}")


def tables(data: dict[str, Any], key: str, filename: str) -> list[dict[str, Any]]:
    """`data[key]` as a list of tables (`[[key]]`); anything else left out, the file copied aside."""
    value = data.get(key, [])
    if isinstance(value, list) and all(isinstance(v, dict) for v in value):
        return value
    keep_copy(filename, f"'{key}' isn't a list of tables ([[{key}]])")
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def section(data: dict[str, Any], key: str, filename: str) -> dict[str, Any]:
    """`data[key]` as a table (`[key]`); anything else left out, the file copied aside."""
    value = data.get(key, {})
    if isinstance(value, dict):
        return value
    keep_copy(filename, f"[{key}] isn't a table")
    return {}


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
    try:
        raw = path.read_bytes()
    except (
        FileNotFoundError
    ):  # first use; the read decides, since a lookup takes any error for "none" (R71-1)
        return {}
    except (
        OSError
    ) as e:  # perhaps passing (EIO): the file isn't moved, only kept from being saved over (R68-2)
        logger.error("storage_load_failed path=%s error=%r", path, e)
        _protect(
            path,
            f"{filename} couldn't be read ({e.strerror or e}); it won't be saved over this session",
        )
        return {}
    try:
        data = tomllib.loads(_decoded(path, raw))
    except (tomllib.TOMLDecodeError, RecursionError) as e:  # RecursionError: deep nesting (R69-8)
        logger.error("storage_load_failed path=%s error=%r", path, e)
        _set_aside(path, e)
        return {}
    return data


def save_toml(filename: str, data: dict[str, Any]) -> None:
    path = config_dir() / filename
    if _refused_save(path):
        return
    try:
        _write_atomic(path, tomli_w.dumps(data).encode("utf-8"))
    except OSError as e:
        _save_failed(path, e)
        return
    _saved(path)


def read_text(filename: str) -> str:
    path = config_dir() / filename
    try:
        data = path.read_bytes()
    except FileNotFoundError:  # first use (R71-1, as load_toml)
        return ""
    except OSError as e:
        logger.error("storage_read_failed path=%s error=%r", path, e)
        _protect(
            path,
            f"{filename} couldn't be read ({e.strerror or e}); it won't be saved over this session",
        )
        return ""
    return _decoded(path, data)


def write_text(filename: str, content: str) -> None:
    path = config_dir() / filename
    if _refused_save(path):
        return
    try:
        _write_atomic(path, content.encode("utf-8"))
    except OSError as e:
        _save_failed(path, e)
        return
    _saved(path)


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
    except (OSError, json.JSONDecodeError, RecursionError) as e:
        logger.error("storage_load_failed path=%s error=%r", path, e)
        return None
