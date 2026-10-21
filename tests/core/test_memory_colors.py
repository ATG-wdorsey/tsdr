"""Q165: a memory's color is stored as #rrggbb, the form every reader parses; a bad one never ends the app."""

from __future__ import annotations

from pathlib import Path

import pytest

from tsdr.core.memories import MemoryStore, normalize_color


@pytest.mark.parametrize(
    ("given", "stored"),
    [("#FF0000", "#ff0000"), ("ff0000", "#ff0000"), ("#f00", "#ff0000"), (" 0aF ", "#00aaff")],
)
def test_the_hex_forms_are_stored_as_rrggbb(given: str, stored: str) -> None:
    assert normalize_color(given) == stored


@pytest.mark.parametrize("given", ["bogus", "red", "#ff00", "#gg0000", "", "#ff0000ff"])
def test_anything_else_is_refused(given: str) -> None:
    with pytest.raises(ValueError, match="not a color"):
        normalize_color(given)


def test_a_bad_color_in_the_file_keeps_its_memory(tmp_path: Path) -> None:
    # Saved by an older tsdr from `memory add --color ff0000` (no #), it ended the app at
    # every start while the memory was in view.
    entries = [("a", "bogus"), ("b", "ff0000"), ("c", "#f00"), ("d", "#FF0000")]
    (tmp_path / "memories.toml").write_text(
        "".join(
            f'[[memory]]\nid = "{mid}"\nfrequency = 146520000\nname = "{mid}"\nbandwidth = 12500\n'
            f'color = "{color}"\n[memory.audio_spec]\nmode = "NFM"\n'
            for mid, color in entries
        )
    )
    store = MemoryStore()
    store.load()
    assert {m.id: m.color for m in store.all()} == {
        "a": None,
        "b": "#ff0000",
        "c": "#ff0000",
        "d": "#ff0000",
    }


def test_a_color_that_isnt_text_keeps_its_memory(tmp_path: Path) -> None:
    # R67-2: a hand-edited `color = 123` passed as short hex, then failed validation: the memory was dropped.
    (tmp_path / "memories.toml").write_text(
        '[[memory]]\nid = "a"\nfrequency = 146520000\nname = "a"\nbandwidth = 12500\ncolor = 123\n'
        '[memory.audio_spec]\nmode = "NFM"\n'
    )
    store = MemoryStore()
    store.load()
    assert [(m.id, m.color) for m in store.all()] == [("a", None)]


@pytest.mark.parametrize("content", ["memory = 1\n", '[memory]\nid = "a"\nname = "a"\n'])
def test_a_file_of_the_wrong_shape_loads_and_is_kept(tmp_path: Path, content: str) -> None:
    # O3: `memory = 1` stopped tsdr at startup (TypeError); `[memory]` for `[[memory]]` dropped
    # its entries, and the next save wrote `memory = []` over them.
    (tmp_path / "memories.toml").write_text(content)
    store = MemoryStore()
    store.load()
    store.save()
    kept = [p for p in tmp_path.iterdir() if ".unreadable-" in p.name]
    assert store.all() == [] and len(kept) == 1 and kept[0].read_text() == content
