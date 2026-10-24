"""What tsdr starts from: its saved preferences applied and its stores loaded, the same for the app and headless runs
(headless used to start from defaults, and its saves wrote them over the user's `[ui]` and `[tuning]`)."""

from __future__ import annotations

from typing import Any

from tsdr.core.band_stack import init_band_stack
from tsdr.core.bandplans import init_bandplan_store
from tsdr.core.clock_sync import get_clock_sync_monitor
from tsdr.core.devices import init_device_store
from tsdr.core.directory.favorites import init_favorites_store
from tsdr.core.memories import init_memory_store
from tsdr.core.preferences import restore_bandplan, restore_engine_config, restore_tuning_state
from tsdr.core.tuning_state import TuningState, init_tuning_state
from tsdr.tui.model import UIModel


def restore_saved_state(prefs: dict[str, Any]) -> tuple[UIModel, TuningState]:
    """`prefs` (`load_preferences()`) applied and the stores loaded; the UI model and tuning state to start from. Needs
    the engine and the clock sync monitor made first. Every writer then saves from what was loaded."""
    model = UIModel.initial(prefs)
    if model.ntp_server:
        get_clock_sync_monitor().set_server(model.ntp_server)
    restore_engine_config(prefs)
    init_memory_store()
    init_band_stack()
    init_bandplan_store()
    init_device_store()
    init_favorites_store()
    restore_bandplan(prefs)
    tuning_state = init_tuning_state()
    restore_tuning_state(tuning_state, prefs)
    return model, tuning_state
