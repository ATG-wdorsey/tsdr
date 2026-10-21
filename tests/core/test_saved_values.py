"""Q170 (round 69): what another tsdr version saved that this one doesn't know, and a timezone the machine lacks, never
stop tsdr: left out, the file kept as it was, the user told."""

from __future__ import annotations

from pathlib import Path

import pytest

from tsdr.core import storage
from tsdr.core.band_stack import BandStackStore
from tsdr.core.devices import DeviceStore
from tsdr.core.memories import MemoryStore
from tsdr.core.preferences import load_preferences, restore_engine_config, restore_tuning_state
from tsdr.core.sdr import engine as engine_module
from tsdr.core.sdr.engine import SDREngine
from tsdr.core.tuning_state import init_tuning_state
from tsdr.tui.model import UIModel


def _kept(tmp_path: Path) -> list[Path]:
    return [p for p in tmp_path.iterdir() if ".unreadable-" in p.name]


def test_a_device_saved_by_another_version_loads_with_what_this_one_knows(tmp_path: Path) -> None:
    # An unknown decoder ended tsdr at startup (KeyError in the UI); an unknown sample format
    # in the restore (ValueError outside its guard).
    text = (
        '[[device]]\nid = "a"\ntype = "mock"\nsample_format = "future_iq"\nfft_window = "kaiser"\n'
        '[device.audio_spec]\nmode = "NFM"\ndecoder = "FT9"\n'
        '[[device]]\nid = "b"\ntype = "mock"\nkept_mode = "M17"\n[device.audio_spec]\nmode = "M17"\n'
    )
    (tmp_path / "devices.toml").write_text(text)
    store = DeviceStore()
    store.load()
    a, b = sorted(store.all(), key=lambda d: d.id)
    assert a.sample_format is None and a.fft_window is None and a.audio_spec is not None
    assert a.audio_spec.mode == "NFM" and a.audio_spec.decoder is None
    assert b.audio_spec is None and b.kept_mode is None
    assert [p.read_text() for p in _kept(tmp_path)] == [text]
    assert any("not known to this version" in t for t in storage.take_notices())


def test_a_memory_with_an_unknown_decoder_loads_without_it(tmp_path: Path) -> None:
    # Its recall ended tsdr (the decoder unknown to `set_audio_demod`).
    (tmp_path / "memories.toml").write_text(
        '[[memory]]\nid = "m"\nfrequency = 146520000\nname = "m"\nbandwidth = 12500\n'
        '[memory.audio_spec]\nmode = "NFM"\ndecoder = "FT9"\n'
    )
    store = MemoryStore()
    store.load()
    assert [(m.audio_spec.mode, m.audio_spec.decoder) for m in store.all()] == [("NFM", None)]
    assert len(_kept(tmp_path)) == 1


@pytest.mark.parametrize(("mode", "kept"), [("M17", False), ("NFM", True)])
def test_ab_saved_by_another_version(tmp_path: Path, mode: str, kept: bool) -> None:
    # An unknown mode reached `set_audio_demod` on A/B (ValueError, uncaught).
    (tmp_path / "config.toml").write_text(
        f"[tuning.previous]\nfrequency_hz = 146520000.0\nbandwidth_hz = 12500.0\n"
        f'[tuning.previous.spec]\nmode = "{mode}"\ndecoder = "FT9"\n'
    )
    state = init_tuning_state()
    restore_tuning_state(state, load_preferences())
    assert (state.previous is not None) == kept
    if state.previous is not None:
        assert state.previous.spec.decoder is None
    assert len(_kept(tmp_path)) == 1


def test_a_timezone_this_machine_lacks_shows_local_time(tmp_path: Path) -> None:
    # Synced from a machine with newer tzdata, it ended tsdr at mount (ZoneInfoNotFoundError).
    (tmp_path / "config.toml").write_text('[ui]\ntimezone = "Mars/Olympus_Mons"\n')
    assert UIModel.initial(load_preferences()).timezone is None
    assert len(_kept(tmp_path)) == 1


def test_a_device_this_version_cant_restore_stays_in_the_file(tmp_path: Path) -> None:
    # R70-2: a device of a type this version lacks (a newer version's, then a rollback) was
    # deleted from devices.toml at the first device save.
    (tmp_path / "devices.toml").write_text('[[device]]\nid = "x"\ntype = "future_sdr"\n')
    store = DeviceStore()
    store.load()
    store.hold(store.all()[0], "has a type this version doesn't know ('future_sdr')")
    store.snapshot(devices=[], focused=None)
    assert 'type = "future_sdr"' in (tmp_path / "devices.toml").read_text()


def test_a_band_register_in_a_mode_this_version_lacks_is_copied_before_tuning_writes_over_it(
    tmp_path: Path,
) -> None:
    # R71-2: only the sub-settings were checked; at startup the band writeback wrote the
    # device's fallback state (RAW) over the active register, with no copy and no notice.
    text = (
        '[[bandstack]]\ncurrent_idx = 0\n[bandstack.band]\nkey = 8\nname = "2m"\n'
        "start = 144000000\nend = 148000000\n"
        "[[bandstack.registers]]\nslot = 0\nfrequency = 146520000\nbandwidth = 12500\n"
        '[bandstack.registers.audio_spec]\nmode = "M17"\n'
    )
    (tmp_path / "band_stack.toml").write_text(text)
    store = BandStackStore()
    store.load()
    register = store.get_register(8, 0)
    assert register is not None and register.audio_spec.mode == "M17"
    assert [p.read_text() for p in _kept(tmp_path)] == [text]
    assert any("mode 'M17'" in t for t in storage.take_notices())


def test_a_memory_in_a_mode_this_version_lacks_is_kept_and_told(tmp_path: Path) -> None:
    # R71-2's class: kept in the store and its saves, but neither told nor copied.
    text = (
        '[[memory]]\nid = "m"\nfrequency = 146520000\nname = "m"\nbandwidth = 12500\n'
        '[memory.audio_spec]\nmode = "M17"\n'
    )
    (tmp_path / "memories.toml").write_text(text)
    store = MemoryStore()
    store.load()
    store.save()
    assert 'mode = "M17"' in (tmp_path / "memories.toml").read_text()
    assert [p.read_text() for p in _kept(tmp_path)] == [text]


def test_engine_choices_another_version_has_keep_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R71-2's class (L70-2): ignored, and the next engine save wrote the current values over them.
    monkeypatch.setattr(engine_module, "_active_engine", SDREngine())
    text = "[engine]\nwfm_de_emphasis_us = 25\nflac_level = 12\n"
    (tmp_path / "config.toml").write_text(text)
    restore_engine_config(load_preferences())
    assert [p.read_text() for p in _kept(tmp_path)] == [text]


def test_a_layout_panel_another_version_has_keeps_the_file(tmp_path: Path) -> None:
    # R71-2's class (R70-4): left out, and the next [ui] flush wrote the layout without it.
    text = '[ui.layout.left]\npanels = ["demod", "future-panel"]\n'
    (tmp_path / "config.toml").write_text(text)
    assert "demod" in UIModel.initial(load_preferences()).layout.left.panels
    assert [p.read_text() for p in _kept(tmp_path)] == [text]
