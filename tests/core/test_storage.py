"""Saved text files the app reads back at startup or on a key (histories)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tsdr.core import storage


def test_a_history_that_is_not_utf8_still_reads(tmp_path: Path) -> None:
    # A Latin-1 edit, or a damaged file: `f` + Up ended the app with UnicodeDecodeError.
    (tmp_path / "frequency_history").write_bytes(b"146.52\ncaf\xe9\n7074k\n")
    lines = storage.read_text("frequency_history").splitlines()
    assert lines[0] == "146.52" and lines[2] == "7074k"


def test_a_store_that_is_not_utf8_keeps_its_entries(tmp_path: Path) -> None:
    # A memory named in Latin-1 stopped tsdr from starting (UnicodeDecodeError); skipping
    # the file would lose every other memory, and the next save would write it empty.
    (tmp_path / "memories.toml").write_bytes(
        b'[[memory]]\nname = "Caf\xe9"\nfrequency = 146520000\n'
        b'[[memory]]\nname = "Repeater"\nfrequency = 147360000\n'
    )
    memories = storage.load_toml("memories.toml")["memory"]
    assert [m["frequency"] for m in memories] == [146520000, 147360000]


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32", "latin-1"])
def test_a_bandplan_in_another_encoding_loads(tmp_path: Path, encoding: str) -> None:
    # JSON's own encodings (a BOM, UTF-16, UTF-32) as json.load read them; Latin-1 as damaged.
    (tmp_path / "plan.json").write_bytes('{"name": "Café", "bands": []}'.encode(encoding))
    assert storage.load_json("plan.json")["bands"] == []


def test_a_save_where_the_config_directory_cant_be_made_is_logged_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Q166: the directory's mkdir ran outside the save's guard, so a key that saves (a memory,
    # a history) could end the app when the config directory can't be made.
    (tmp_path / "a_file").write_text("")
    monkeypatch.setattr(storage, "config_dir", lambda: tmp_path / "a_file" / "cfg")
    storage.save_toml("memories.toml", {"memory": []})
    storage.write_text("frequency_history", "146.52\n")


def test_a_save_that_fails_midway_leaves_the_saved_file_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R67-1/O1: a save truncated the file and then wrote it, so a full disk left half a file and
    # the next start loaded no memories; and a failed save was only logged.
    storage.save_toml("memories.toml", {"memory": [{"name": "kept"}]})
    before = (tmp_path / "memories.toml").read_bytes()
    failed: list[str] = []
    storage.set_notice_hook(failed.append)

    def full(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(storage.os, "fsync", full)
    try:
        storage.save_toml("memories.toml", {"memory": [{"name": "kept"}, {"name": "new"}]})
    finally:
        storage.set_notice_hook(None)
    assert (tmp_path / "memories.toml").read_bytes() == before
    assert failed == ["Not saved: memories.toml (No space left on device)"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["memories.toml"]


def test_a_file_that_cant_be_read_is_set_aside_not_written_over(tmp_path: Path) -> None:
    # Its store loaded empty, and the next save wrote over it: every memory gone for good.
    (tmp_path / "memories.toml").write_bytes(b'[[memory]]\nname = "half a fi')
    assert storage.load_toml("memories.toml") == {}
    kept = [p for p in tmp_path.iterdir() if p.name.startswith("memories.toml.unreadable-")]
    assert len(kept) == 1 and kept[0].read_bytes() == b'[[memory]]\nname = "half a fi'
    storage.save_toml("memories.toml", {"memory": []})
    assert kept[0].read_bytes() == b'[[memory]]\nname = "half a fi'


def test_a_save_keeps_a_symlinked_file_a_link_with_its_permissions(tmp_path: Path) -> None:
    # Dotfile managers link config files; the replace happens at the link's target.
    target = tmp_path / "dotfiles" / "memories.toml"
    target.parent.mkdir()
    target.write_text("")
    target.chmod(0o600)
    (tmp_path / "memories.toml").symlink_to(target)
    storage.save_toml("memories.toml", {"memory": [{"name": "x"}]})
    assert (tmp_path / "memories.toml").is_symlink()
    assert b"x" in target.read_bytes() and target.stat().st_mode & 0o777 == 0o600


def test_the_temporary_file_is_never_less_private_than_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R68-5: it had the umask's mode until a chmod after the data (beside a 0600 devices.toml).
    storage.save_toml("devices.toml", {"device": []})
    (tmp_path / "devices.toml").chmod(0o600)
    seen: list[int] = []
    real_fsync = storage.os.fsync

    def fsync(fd: int) -> None:
        seen.append(storage.os.fstat(fd).st_mode & 0o777)
        real_fsync(fd)

    monkeypatch.setattr(storage.os, "fsync", fsync)
    storage.save_toml("devices.toml", {"device": [{"id": "pluto"}]})
    storage.save_toml("new.toml", {})
    assert seen == [0o600, 0o600]
    assert (tmp_path / "devices.toml").stat().st_mode & 0o777 == 0o600


def test_two_unreadable_files_in_one_second_are_both_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R68-3: the second took the first's name.
    monkeypatch.setattr(storage.time, "strftime", lambda _fmt: "20261020-230000")
    for text in (b"first = ", b"second = "):
        (tmp_path / "memories.toml").write_bytes(text)
        storage.load_toml("memories.toml")
    kept = sorted(p.read_bytes() for p in tmp_path.iterdir() if ".unreadable-" in p.name)
    assert kept == [b"first = ", b"second = "]


def test_an_unreadable_symlinked_file_sets_its_target_aside(tmp_path: Path) -> None:
    # R68-4: the link was set aside, and later saves made a regular file in its place.
    target = tmp_path / "dotfiles" / "memories.toml"
    target.parent.mkdir()
    target.write_bytes(b"broken = ")
    (tmp_path / "memories.toml").symlink_to(target)
    assert storage.load_toml("memories.toml") == {}
    storage.save_toml("memories.toml", {"memory": []})
    assert (tmp_path / "memories.toml").is_symlink() and target.read_bytes() == b"memory = []\n"
    assert [p.read_bytes() for p in target.parent.iterdir() if ".unreadable-" in p.name] == [
        b"broken = "
    ]


def test_a_file_that_cant_be_read_now_is_neither_moved_nor_saved_over(tmp_path: Path) -> None:
    # R68-2/L4: a passing read error moved a good file aside; a file that couldn't be set aside
    # was written over by a later save.
    path = tmp_path / "config.toml"
    path.write_bytes(b"[engine]\naudio_volume = 0.5\n")
    path.chmod(0)
    notices: list[str] = []
    storage.set_notice_hook(notices.append)
    try:
        assert storage.load_toml("config.toml") == {}
        path.chmod(0o600)
        storage.save_toml("config.toml", {"ui": {}})
    finally:
        storage.set_notice_hook(None)
    assert path.read_bytes() == b"[engine]\naudio_volume = 0.5\n"
    assert (
        len(notices) == 2
        and "won't be saved over" in notices[0]
        and notices[1].startswith("Not saved")
    )


def test_notices_before_the_app_and_after_it_are_held(tmp_path: Path) -> None:
    # R68-1: a file set aside at startup was only in the log; L1: so were the saves at exit.
    (tmp_path / "memories.toml").write_bytes(b"broken = ")
    storage.load_toml("memories.toml")
    shown: list[str] = []
    storage.set_notice_hook(lambda text: shown.append(text) or storage.notice_shown(text))
    storage.set_notice_hook(None)
    assert len(shown) == 1 and "kept as memories.toml.unreadable-" in shown[0]
    storage._protected.add(storage._real(tmp_path / "memories.toml"))
    storage.save_toml("memories.toml", {})
    assert [t.split(":")[0] for t in storage.take_notices()] == ["Not saved"]


def test_a_save_that_keeps_failing_says_so_once_until_it_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R69-3: every failed flush added a line to the console.
    notices: list[str] = []
    storage.set_notice_hook(lambda text: notices.append(text) or True)
    real = storage._write_atomic

    def full(_path: Path, _data: bytes) -> None:
        raise OSError(28, "No space left on device")

    try:
        monkeypatch.setattr(storage, "_write_atomic", full)
        for _ in range(3):
            storage.save_toml("config.toml", {})
        monkeypatch.setattr(storage, "_write_atomic", real)
        storage.save_toml("config.toml", {})
        monkeypatch.setattr(storage, "_write_atomic", full)
        storage.save_toml("config.toml", {})
    finally:
        storage.set_notice_hook(None)
    assert len(notices) == 2


def test_a_notice_the_app_cant_take_is_held(tmp_path: Path) -> None:
    # R69-13: a notice posted after the app's queue closed was lost.
    storage.set_notice_hook(lambda _text: False)
    try:
        (tmp_path / "memories.toml").write_bytes(b"broken = ")
        storage.load_toml("memories.toml")
    finally:
        storage.set_notice_hook(None)
    assert len(storage.take_notices()) == 1


def test_a_file_unreadable_at_the_start_stays_protected_when_it_reads_again(tmp_path: Path) -> None:
    # R70-1: lifting the protection on a later whole read (R69-4) let the next flush write the
    # startup defaults over the user's [ui], the app having started without it.
    path = tmp_path / "config.toml"
    path.write_bytes(b'[ui]\ntimezone = "Europe/Paris"\n')
    path.chmod(0)
    storage.load_toml("config.toml")
    path.chmod(0o600)
    prefs = storage.load_toml("config.toml")
    prefs["ui"] = {"timezone": ""}
    storage.save_toml("config.toml", prefs)
    assert path.read_bytes() == b'[ui]\ntimezone = "Europe/Paris"\n'


def test_a_copy_cut_short_is_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # R70-5: a failed copy left a truncated file named like a full one.
    (tmp_path / "memories.toml").write_bytes(b"x" * 4096)
    real_fdopen = storage.os.fdopen

    def short(fd: int, mode: str):
        f = real_fdopen(fd, mode)

        class _Short:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                f.close()
                return False

            def fileno(self):
                return f.fileno()

            def write(self, data):
                f.write(data[:100])
                raise OSError(28, "No space left on device")

        return _Short()

    monkeypatch.setattr(storage.os, "fdopen", short)
    storage.keep_copy("memories.toml", "a test")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["memories.toml"]


def test_each_reason_is_told_with_one_copy(tmp_path: Path) -> None:
    # R69-10: a second bad section got no notice.
    (tmp_path / "config.toml").write_bytes(b"engine = 1\nui = 2\n")
    data = storage.load_toml("config.toml")
    storage.section(data, "engine", "config.toml")
    storage.section(data, "ui", "config.toml")
    assert len(storage.take_notices()) == 2
    assert len([p for p in tmp_path.iterdir() if ".unreadable-" in p.name]) == 1


def test_a_deeply_nested_file_is_set_aside(tmp_path: Path) -> None:
    # R69-8: RecursionError escaped the load.
    (tmp_path / "memories.toml").write_bytes(b"a = " + b"[" * 100_000)
    assert storage.load_toml("memories.toml") == {}
    assert [p for p in tmp_path.iterdir() if ".unreadable-" in p.name]


def _lookups_fail(
    monkeypatch: pytest.MonkeyPatch,
    *paths: Path,
    once: bool,
    calls: tuple[str, ...] = ("stat", "lstat"),
) -> None:
    """`stat` and `lstat` of each path fail (EIO): a passing error on its lookup (once) or a damaged entry."""
    for name in calls:
        real = getattr(storage.os, name)
        failing_paths = {str(p) for p in paths}

        def failing(p, *args, _real=real, _paths=failing_paths, **kwargs):
            if isinstance(p, str | Path) and str(p) in _paths:
                if once:
                    _paths.discard(str(p))
                raise OSError(5, "Input/output error")
            return _real(p, *args, **kwargs)

        monkeypatch.setattr(storage.os, name, failing)


def test_a_lookup_that_fails_isnt_taken_for_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R71-1: `Path.exists()` answers False for any error; the loads then gave the defaults and
    # the next save wrote them over the file, with no copy and no notice.
    (tmp_path / "config.toml").write_bytes(b'[ui]\ntimezone = "Europe/Paris"\n')
    (tmp_path / "frequency_history").write_bytes(b"146.52\n")
    _lookups_fail(monkeypatch, tmp_path / "config.toml", tmp_path / "frequency_history", once=True)
    assert storage.load_toml("config.toml") == {"ui": {"timezone": "Europe/Paris"}}
    assert storage.read_text("frequency_history") == "146.52\n"
    assert storage.load_toml("memories.toml") == {}  # no file: first use, saved normally
    storage.save_toml("memories.toml", {})
    assert (tmp_path / "memories.toml").exists() and not storage._protected


def test_a_copy_isnt_skipped_by_a_failing_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R71-1's class: keep_copy's own existence check skipped the copy and the protection.
    (tmp_path / "memories.toml").write_bytes(b"memory = 1\n")
    _lookups_fail(monkeypatch, tmp_path / "memories.toml", once=True)
    storage.keep_copy("memories.toml", "a test")
    kept = [p for p in tmp_path.iterdir() if ".unreadable-" in p.name]
    assert [p.read_bytes() for p in kept] == [b"memory = 1\n"]


def test_a_set_aside_never_replaces_an_earlier_kept_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R71-1's class: the free name was found by a lookup that takes an error for "free", and the
    # rename then replaced the file of that name.
    monkeypatch.setattr(storage.time, "strftime", lambda _fmt: "20261021-000000")
    earlier = tmp_path / "memories.toml.unreadable-20261021-000000"
    earlier.write_bytes(b"earlier")
    (tmp_path / "memories.toml").write_bytes(b"broken = ")
    _lookups_fail(monkeypatch, earlier, once=False)
    storage.load_toml("memories.toml")
    assert earlier.read_bytes() == b"earlier"
    assert (tmp_path / "memories.toml.unreadable-20261021-000000-2").read_bytes() == b"broken = "


def test_a_notice_taken_but_never_shown_is_printed_at_exit(tmp_path: Path) -> None:
    # R71-3: a notice the app's queue took as Quit closed it was neither shown nor printed.
    storage.set_notice_hook(lambda _text: True)  # taken, never shown
    try:
        (tmp_path / "memories.toml").write_bytes(b"broken = ")
        storage.load_toml("memories.toml")
        storage.notice("shown")
        storage.notice_shown("shown")
    finally:
        storage.set_notice_hook(None)
    notices = storage.take_notices()
    assert len(notices) == 1 and notices[0].startswith("memories.toml couldn't be read")


def _linked_config(tmp_path: Path) -> tuple[Path, Path]:
    target = tmp_path / "dotfiles" / "config.toml"
    target.parent.mkdir()
    target.write_bytes(b'[ui]\ntimezone = "Europe/Paris"\n')
    link = tmp_path / "config.toml"
    link.symlink_to(target)
    return link, target


def test_a_link_whose_lookup_fails_isnt_replaced_by_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R71-1's class: `realpath` took a link whose lookup failed for a file, and the save replaced
    # the link with a file.
    link, target = _linked_config(tmp_path)
    _lookups_fail(monkeypatch, link, once=False, calls=("lstat",))  # the link's own entry
    storage.save_toml("config.toml", {"ui": {}})
    assert link.readlink() == target  # (`is_symlink` would take the failing lookup too)
    assert target.read_bytes() == b'[ui]\ntimezone = "Europe/Paris"\n'


def test_a_protection_doesnt_rest_on_one_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R71-1's class: protected under the resolved path, a file was saved over when a later lookup
    # of the link failed.
    link, target = _linked_config(tmp_path)
    target.chmod(0)
    storage.load_toml("config.toml")
    target.chmod(0o600)
    _lookups_fail(monkeypatch, link, once=True)
    storage.save_toml("config.toml", {"ui": {}})
    assert target.read_bytes() == b'[ui]\ntimezone = "Europe/Paris"\n'
