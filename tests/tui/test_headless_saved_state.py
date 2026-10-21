"""Q173 (round 72's R72-1): a headless run starts from what was saved, as the app does, so its saves keep it."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tsdr import headless
from tsdr.core import band_stack, bandplans, devices, memories, tuning_state
from tsdr.core.directory import favorites
from tsdr.core.preferences import load_preferences, save_tuning_state
from tsdr.core.sdr import engine as engine_module
from tsdr.tui import saved_state
from tsdr.tui.commands.registry import COMMANDS
from tsdr.tui.model import store as ui_store


def test_a_headless_run_saves_from_what_was_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Headless started from defaults: a `time` command wrote the default [ui] over the saved one,
    # and a recall's save wrote [tuning] from an empty state.
    for module, name in (
        (engine_module, "_active_engine"),
        (memories, "_store"),
        (band_stack, "_store"),
        (bandplans, "_store"),
        (devices, "_store"),
        (favorites, "_store"),
        (tuning_state, "_state"),
        (ui_store, "_store"),
    ):
        monkeypatch.setattr(module, name, getattr(module, name))  # put back after the run
    for name in ("exit", "quit"):  # headless puts its own in the registry
        monkeypatch.setitem(COMMANDS, name, COMMANDS[name])
    monkeypatch.setattr(headless, "_shutdown", threading.Event())
    monkeypatch.setattr(headless.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(headless, "init_clock_sync_monitor", lambda: None)
    monkeypatch.setattr(
        saved_state, "get_clock_sync_monitor", lambda: None
    )  # never reached: no NTP server
    monkeypatch.setattr(
        headless, "get_clock_sync_monitor", lambda: SimpleNamespace(shutdown=lambda: None)
    )
    (tmp_path / "config.toml").write_text(
        '[ui]\ndb_min = -125.0\ndb_max = -15.0\n[ui.layout.left]\npanels = ["demod"]\nactive = "demod"\n'
        "[tuning]\ncurrent_band_key = 8\n[tuning.steps]\nNFM = 12500.0\n"
    )
    headless.run_headless(["time hide", "exit"])
    ui = load_preferences()["ui"]
    assert (ui["db_min"], ui["db_max"], ui["clock_visible"]) == (-125.0, -15.0, False)
    assert ui["layout"]["left"]["active"] == "demod"
    state = tuning_state.get_tuning_state()
    save_tuning_state(state)  # what a recall's A/B save writes
    assert load_preferences()["tuning"] == {"steps": {"NFM": 12500.0}, "current_band_key": 8}
