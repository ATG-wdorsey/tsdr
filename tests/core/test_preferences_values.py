"""Q170 (O3): a hand-edited value in config.toml leaves its section at the defaults, and the file is kept; tsdr
starts."""

from __future__ import annotations

from pathlib import Path

import pytest

from tsdr.core import storage
from tsdr.core.preferences import load_preferences, restore_engine_config, restore_tuning_state
from tsdr.core.sdr import engine as engine_module
from tsdr.core.sdr.engine import SDREngine
from tsdr.core.tuning_state import init_tuning_state
from tsdr.tui.model import UIModel


def test_bad_values_start_with_the_defaults_and_keep_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_module, "_active_engine", SDREngine())
    text = '[engine]\naudio_volume = "loud"\n[ui]\ndb_min = "x"\n[tuning]\ncurrent_band_key = "x"\nbandplan = 3\n'
    (tmp_path / "config.toml").write_text(text)
    prefs = load_preferences()
    restore_engine_config(prefs)
    restore_tuning_state(init_tuning_state(), prefs)
    assert UIModel.initial(prefs) == UIModel()
    kept = [p for p in tmp_path.iterdir() if ".unreadable-" in p.name]
    assert len(kept) == 1 and kept[0].read_text() == text
    assert storage.take_notices()
