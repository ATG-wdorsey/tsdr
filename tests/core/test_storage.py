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
    failed: list[Path] = []
    storage.set_save_failed_hook(lambda path, error: failed.append(path))

    def full(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(storage.os, "fsync", full)
    try:
        storage.save_toml("memories.toml", {"memory": [{"name": "kept"}, {"name": "new"}]})
    finally:
        storage.set_save_failed_hook(None)
    assert (tmp_path / "memories.toml").read_bytes() == before
    assert failed == [tmp_path / "memories.toml"]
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
