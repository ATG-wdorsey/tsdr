from __future__ import annotations

from typing import assert_never

from textual import events
from textual.css.query import NoMatches
from textual.timer import Timer

from tsdr.core.bandplans import find_band_at, get_bandplan_store
from tsdr.core.demod_spec import DemodSpec
from tsdr.core.events.events import MemoriesChangedEvent
from tsdr.core.memories import Memory, get_memory_store
from tsdr.core.sdr.device_context import DeviceState
from tsdr.core.sdr.engine import get_engine
from tsdr.core.sdr.exceptions import SDRException
from tsdr.core.tuning import active_demod_spec, current_spec_or_default
from tsdr.core.units import parse_dial
from tsdr.radio.audio_decoders import AUDIO_DECODERS, carried_decoder, with_decoder
from tsdr.radio.decoders.dmr.decoder import AUDIO_SLOT_CHOICES
from tsdr.radio.decoders.p25.units import format_alias
from tsdr.radio.dsp.rnnoise import rnnoise_available
from tsdr.tui._mixin_base import MixinBase
from tsdr.tui.commands._format import freq_mhz, safe
from tsdr.tui.commands.sdr.p25 import choose_site
from tsdr.tui.console import ConsoleWidget, TerminalInput
from tsdr.tui.inline_edit import InlineEditor
from tsdr.tui.keybindings import (
    CHORD_LABELS,
    DECODER_CHORD_MODES,
    DEMOD_CHORD_MODES,
    P25_PANEL_PASSTHROUGH,
    PAUSE_ALLOWED,
    Action,
    Context,
    build_lookup,
    chord_prompt,
)
from tsdr.tui.markup import ZERO_WIDTH_SPACE, to_text
from tsdr.tui.model import Edge, adjusted_db_max, adjusted_db_min
from tsdr.tui.model.store import get_ui_store
from tsdr.tui.pause import PAUSED_HINT, focused_paused
from tsdr.tui.widgets import SpectrumWidget
from tsdr.tui.widgets.p25_panel import UnitTarget
from tsdr.tui.widgets.p25_widget import P25Widget
from tsdr.tui.widgets.status_prompt import StatusPrompt

_LOOKUP = build_lookup()


# `u` / `U`: fine enough to set the squelch, and with it SEARCH's trigger, just above the noise.
SQUELCH_STEP_DB = 1.0

# Time to press a chord's second key; long enough to read the `D` choices.
CHORD_TIMEOUT_S = 5.0

FREQUENCY_PROMPT = "Frequency: "

P25_PANEL_HINT = (
    "P25 panel: ↑↓ rows  ←→ views  space follow/watch  a/n all/none  N new  e rescan  p priority  t NAC/all  r name"
    "  Del delete"
    "  Tab back"
)  # the systems view's: `p25_panel.SYSTEMS_HINT`


def _blocked_while_paused(action: Action | None, key: str) -> bool:
    if action is not None:
        return action not in PAUSE_ALLOWED
    # Ctrl+digits recall a band (a retune); plain and Alt+ digits work the panels.
    head, _, tail = key.rpartition("+")
    return head == "ctrl" and tail.isdigit()


class KeyboardMixin(MixinBase):
    """Handles keyboard shortcuts for autocomplete and frequency/bandwidth tuning."""

    _pending_delete: Memory | None = None
    _pending_delete_timer: Timer | None = None
    _pending_demod_timer: Timer | None = None
    _chord: tuple[str, dict[str, str]] = ("Demod", DEMOD_CHORD_MODES)
    _pending_p25_timer: Timer | None = (
        None  # `a` / `n` in the P25 panel waiting for y (its state holds it)
    )
    # which prompt the status line's is: "frequency" (`f`), "p25_alias" (`r`)
    _prompt_kind = "frequency"
    active_inline_editor: InlineEditor | None = None

    def on_key(self, event: events.Key) -> None:
        editor = self.active_inline_editor
        if editor is not None and editor.active:
            editor.handle_key(event)
            return

        if get_ui_store().model.status_prompt is not None:
            self._status_prompt_key(event)
            event.prevent_default()
            event.stop()
            return

        cmd_input = self.query_one("#command-input", TerminalInput)
        if cmd_input.active:
            context = Context.CONSOLE
        elif get_ui_store().model.panel_focus == "p25" and self._p25_widget() is not None:
            context = Context.P25_PANEL
        else:
            if get_ui_store().model.panel_focus is not None:  # its panel has gone
                get_ui_store().update(panel_focus=None)
            context = Context.GLOBAL

        if context is Context.P25_PANEL:
            widget = self._p25_widget()
            if widget is not None and widget.state.pending is not None:
                # Every key answers the confirmation: y acts on the system captured at `a`/`n` (D3), any other
                # cancels it and does nothing else (R44-8).
                self._stop_p25_timer()
                message = widget.state.key("y" if event.key == "y" else "cancel")
                widget.refresh()
                if message is not None:
                    self.show_status(message)
                event.prevent_default()
                event.stop()
                return

        # Pending confirmations consume every key, so they must precede the table lookup.
        if context is Context.GLOBAL:
            if self._pending_delete is not None:
                if event.key == "y":
                    self._confirm_pending_delete()
                else:
                    self._cancel_pending_delete()
                event.prevent_default()
                event.stop()
                return

            if self._pending_demod_timer is not None:
                title, modes = self._chord
                # The prompt shows the keys in upper case, so either case selects.
                mode = modes.get(event.key) or modes.get(event.key.lower())
                self._clear_demod_chord()
                if mode is not None:
                    self._apply_demod_chord(mode, title)
                else:
                    self.show_status(f"{title}: cancelled")
                event.prevent_default()
                event.stop()
                return

        action = _LOOKUP.get((context, event.key))
        passed = False  # a global key passed through the P25 panel
        if context is Context.P25_PANEL and action is None:
            # The panel has the keys, as in vi's modes: a stray letter mustn't retune the radio.
            outside = _LOOKUP.get((Context.GLOBAL, event.key))
            if outside in P25_PANEL_PASSTHROUGH or (
                # Ctrl keys pass, except one whose `y` the panel can't take (deleting a memory).
                outside is not None
                and event.key.startswith("ctrl+")
                and outside is not Action.MEMORY_REMOVE
            ):
                action, passed = outside, True
            elif outside is None and event.key.startswith(("ctrl+", "alt+")):
                # Ctrl+digits (band registers, A/B) and Alt+digits (panel edges).
                if focused_paused() and _blocked_while_paused(None, event.key):
                    self.show_status(PAUSED_HINT)
                else:
                    try:
                        if not self._run_key_family(event.key):
                            self.show_status(self._p25_hint())
                    except SDRException as e:  # as on the global path: the user's to see
                        self._show_error(safe(str(e)))  # escaped as on the console path (R58-3)
                event.prevent_default()
                event.stop()
                return
            else:
                self.show_status(self._p25_hint())
                event.prevent_default()
                event.stop()
                return
        if (
            (context is Context.GLOBAL or passed)
            and focused_paused()
            and _blocked_while_paused(action, event.key)
        ):
            self.show_status(PAUSED_HINT)
            event.prevent_default()
            event.stop()
            return
        if action is not None:
            # An engine error from a shortcut (e.g. an out-of-range tune) is the
            # user's to see, as for commands and mouse gestures; escaping the
            # handler would make Textual exit the app.
            try:
                handled = self._run_action(action)
            except SDRException as e:
                self._show_error(safe(str(e)))
                handled = True
            if handled:
                event.prevent_default()
                event.stop()
            return

        if context is Context.CONSOLE:
            return

        try:
            handled = self._run_key_family(event.key)
        except SDRException as e:
            self._show_error(safe(str(e)))
            handled = True
        if handled:
            event.prevent_default()
            event.stop()

    def _run_key_family(self, key: str) -> bool:
        """Parameterized digit keys; return False to leave the key unconsumed."""
        match key.split("+"):
            case [d] if len(d) == 1 and d.isdigit():
                store = get_ui_store()
                panel_id = next(
                    (pid for hk, pid in store.model.layout.hotkeys if hk == int(d)), None
                )
                if panel_id is not None:
                    store.toggle_panel(panel_id)
            case ["ctrl", d] if len(d) == 1 and d.isdigit():
                if d == "0":
                    self._swap_ab()
                else:
                    self._recall_band(int(d))
            case ["alt", d] if len(d) == 1 and d.isdigit():
                self._cycle_panel_edge(int(d))
            case _:
                return False
        return True

    def _run_action(self, action: Action) -> bool:
        """Return False to leave the key unconsumed."""
        match action:
            case Action.TUNE_DOWN:
                self._tune(-1)
            case Action.TUNE_UP:
                self._tune(1)
            case Action.TUNE_DOWN_COARSE:
                self._tune(-1, coarse=True)
            case Action.TUNE_UP_COARSE:
                self._tune(1, coarse=True)
            case Action.TUNE_DOWN_FINE:
                self._tune(-1, fine=True)
            case Action.TUNE_UP_FINE:
                self._tune(1, fine=True)
            case Action.TUNE_TARGET_PREV:
                self._jump_target(-1)
            case Action.TUNE_TARGET_NEXT:
                self._jump_target(1)
            case Action.TUNE_STEP_NEXT:
                self._cycle_step(True)
            case Action.TUNE_STEP_PREV:
                self._cycle_step(False)
            case Action.TUNE_MODE_TOGGLE:
                self._toggle_center_tuning()
            case Action.LO_OFFSET_BELOW:
                self._toggle_lo_offset("below")
            case Action.LO_OFFSET_ABOVE:
                self._toggle_lo_offset("above")
            case Action.SEARCH_TOGGLE:
                self._toggle_search()
            case Action.SEARCH_EDGE_LOW:
                self._set_search_edge("low")
            case Action.SEARCH_EDGE_HIGH:
                self._set_search_edge("high")
            case Action.SEARCH_LOCKOUT:
                self._lock_out_channel(permanent=False)
            case Action.SEARCH_LOCKOUT_SAVE:
                self._lock_out_channel(permanent=True)
            case Action.SEARCH_UNLOCK:
                self._unlock()
            case Action.SEARCH_VSQ:
                self._toggle_vsq()
            case Action.BANDWIDTH_UP:
                self._adjust_channel_bandwidth(1)
            case Action.BANDWIDTH_DOWN:
                self._adjust_channel_bandwidth(-1)
            case Action.BANDWIDTH_UP_FINE:
                self._adjust_channel_bandwidth(1, fine=True)
            case Action.BANDWIDTH_DOWN_FINE:
                self._adjust_channel_bandwidth(-1, fine=True)
            case Action.GAIN_DOWN:
                self._adjust_gain(-1)
            case Action.GAIN_UP:
                self._adjust_gain(1)
            case Action.GAIN_AGC:
                self._toggle_agc()
            case Action.SQUELCH_DOWN:
                self._adjust_squelch(-1)
            case Action.SQUELCH_UP:
                self._adjust_squelch(1)
            case Action.SQUELCH_OFF:
                self._disable_squelch()
            case Action.VOLUME_UP:
                self._adjust_volume(1)
            case Action.VOLUME_DOWN:
                self._adjust_volume(-1)
            case Action.AUDIO_DENOISE:
                self._toggle_denoise()
            case Action.DMR_SLOT_NEXT:
                self._cycle_dmr_slot(forward=True)
            case Action.DMR_SLOT_PREV:
                self._cycle_dmr_slot(forward=False)
            case Action.DEVICE_TOGGLE:
                self._toggle_device_running()
            case Action.DEMOD_CHORD:
                self._start_demod_chord("Demod", DEMOD_CHORD_MODES)
            case Action.DECODER_CHORD:
                self._start_demod_chord("Decoder", DECODER_CHORD_MODES)
            case Action.FREQUENCY_ENTRY:
                self._open_frequency_entry()
            case Action.PANEL_KEYS:
                get_ui_store().toggle_panel("keys")
            case Action.DISPLAY_IMAGE:
                self._toggle_image_mode()
            case Action.DISPLAY_SPAN_IN:
                self._adjust_spectrum_span(1)
            case Action.DISPLAY_SPAN_OUT:
                self._adjust_spectrum_span(-1)
            case Action.DISPLAY_FLOOR_UP:
                self._adjust_db_floor(1)
            case Action.DISPLAY_FLOOR_DOWN:
                self._adjust_db_floor(-1)
            case Action.DISPLAY_CEILING_UP:
                self._adjust_db_ceiling(1)
            case Action.DISPLAY_CEILING_DOWN:
                self._adjust_db_ceiling(-1)
            case Action.DISPLAY_CENTER_ON_DIAL:
                self._center_view_on_dial()
            case Action.MEMORY_ADD:
                self._quick_add_memory()
            case Action.MEMORY_EDIT:
                self._quick_edit_memory()
            case Action.MEMORY_REMOVE:
                self._quick_remove_memory()
            case Action.CONSOLE_FOCUS:
                self._focus_command_input()
            case Action.CONSOLE_LEAVE:
                self._console_leave()
            case Action.CONSOLE_TAB:
                self._console_tab()
            case Action.CONSOLE_TAB_BACK:
                return self._console_shift_tab()
            case Action.CONSOLE_ESCAPE:
                self._console_escape()
            case Action.CONSOLE_HISTORY_PREV:
                self.query_one("#command-input", TerminalInput).history_up()
            case Action.CONSOLE_HISTORY_NEXT:
                self.query_one("#command-input", TerminalInput).history_down()
            case Action.CONSOLE_SEARCH:
                self.query_one("#command-input", TerminalInput).enter_search()
            case Action.CONSOLE_CLEAR:
                self._clear_console()
            case Action.PANEL_FOCUS:
                self._focus_decoder_panel()
            case Action.P25_LEAVE:
                get_ui_store().update(panel_focus=None)
                self.show_status("Keys back to the spectrum")
            case Action.P25_BACK:
                widget = self._p25_widget()
                message = widget.state.back() if widget is not None else None
                if widget is not None and message is not None:
                    widget.refresh()
                    self.show_status(message)
                else:  # not in a system's sites: Esc gives the keys back, as Tab
                    get_ui_store().update(panel_focus=None)
                    self.show_status("Keys back to the spectrum")
            case (
                Action.P25_UP
                | Action.P25_DOWN
                | Action.P25_PAGE_UP
                | Action.P25_PAGE_DOWN
                | Action.P25_HOME
                | Action.P25_END
                | Action.P25_VIEW_PREV
                | Action.P25_VIEW_NEXT
                | Action.P25_FOLLOW
                | Action.P25_ENTER
                | Action.P25_FOLLOW_ALL
                | Action.P25_FOLLOW_NONE
                | Action.P25_FOLLOW_NEW
                | Action.P25_RESCAN
                | Action.P25_PRIORITY
                | Action.P25_SORT
                | Action.P25_SCOPE
                | Action.P25_ALIAS
                | Action.P25_DELETE
            ):
                self._p25_key(action)
            case _:
                assert_never(action)
        return True

    def _stop_p25_timer(self) -> None:
        if self._pending_p25_timer is not None:
            self._pending_p25_timer.stop()
            self._pending_p25_timer = None

    def _cancel_p25_pending(self) -> None:
        """The confirmation's time ran out."""
        self._pending_p25_timer = None
        widget = self._p25_widget()
        if widget is not None and widget.state.cancel_pending():
            widget.refresh()
            self.show_status("P25: cancelled")

    def _p25_hint(self) -> str:
        """The panel's keys for the status line: the systems view's own there (DESIGN-M4c 12.16b)."""
        widget = self._p25_widget()
        hint = widget.state.hint() if widget is not None else None
        return hint or P25_PANEL_HINT

    def _p25_widget(self) -> P25Widget | None:
        widget = self._reconciler.get("panel:demod:p25")
        return widget if isinstance(widget, P25Widget) else None

    def _focus_decoder_panel(self) -> None:
        widget = self._p25_widget()
        if widget is None:
            self.show_status(
                "Tab: no decoder panel with keys here (the P25 decoder's panel has them)"
            )
            return
        widget.state.anchor()  # D4: the cursor on the row shown
        get_ui_store().update(panel_focus="p25")
        self.show_status(self._p25_hint())

    def on_click(self, event: events.Click) -> None:
        """Any click cancels the P25 panel's pending confirmation (a click is a key other than y), and otherwise acts
        as always (Table E). It doesn't take the panel's keys back: Tab and Esc do."""
        widget = self._p25_widget()
        if widget is not None and widget.state.pending is not None:
            self._stop_p25_timer()
            widget.state.key("cancel")
            widget.refresh()
            self.show_status("P25: cancelled")
        if widget is not None and self._widget_at(event.screen_x, event.screen_y) is widget.parent:
            # the panel's frame (its title and border) is the panel too: the keys, as a click off its rows (Q151)
            self.on_p25_widget_clicked(P25Widget.Clicked(None))

    def _widget_at(self, x: int, y: int) -> object | None:
        """The widget drawn at a screen position (a click reaching the app names its screen, not its widget)."""
        try:
            widget: object = self.screen.get_widget_at(x, y)[0]
        except NoMatches:
            return None
        return widget

    def on_p25_widget_clicked(self, message: P25Widget.Clicked) -> None:
        """A click in the P25 panel gives it the keys, the cursor to the row clicked; not while the console or a
        status-line prompt has them (Table E)."""
        widget = self._p25_widget()
        if widget is None:
            return
        if (
            self.query_one("#command-input", TerminalInput).active
            or get_ui_store().model.status_prompt
        ):
            return
        widget.state.click(message.key)
        widget.refresh()
        if get_ui_store().model.panel_focus != "p25":
            get_ui_store().update(panel_focus="p25")
            self.show_status(self._p25_hint())

    _P25_KEYS = {
        Action.P25_UP: "up",
        Action.P25_DOWN: "down",
        Action.P25_PAGE_UP: "pageup",
        Action.P25_PAGE_DOWN: "pagedown",
        Action.P25_HOME: "home",
        Action.P25_END: "end",
        Action.P25_VIEW_PREV: "left",
        Action.P25_VIEW_NEXT: "right",
        Action.P25_FOLLOW: "space",
        Action.P25_ENTER: "enter",
        Action.P25_FOLLOW_ALL: "a",
        Action.P25_FOLLOW_NONE: "n",
        Action.P25_FOLLOW_NEW: "N",
        Action.P25_RESCAN: "e",
        Action.P25_PRIORITY: "p",
        Action.P25_SORT: "s",
        Action.P25_SCOPE: "t",
        Action.P25_ALIAS: "r",
        Action.P25_DELETE: "delete",
    }

    def _p25_key(self, action: Action) -> None:
        widget = self._p25_widget()
        if widget is None:
            get_ui_store().update(panel_focus=None)
            return
        message = widget.state.key(self._P25_KEYS[action])
        if widget.state.choose is not None:
            # Enter on a site of the systems view: chosen on the panel's device, the focused one (section 6)
            system, site = widget.state.choose
            widget.state.choose = None
            device = get_engine().get_focused_device()
            try:
                if device is None:
                    raise SDRException("No device")
                message = choose_site(device.device_id, system, site)
            except SDRException as e:
                self._show_error(safe(str(e)))
        if widget.state.pending is not None:
            self._stop_p25_timer()
            self._pending_p25_timer = self.set_timer(CHORD_TIMEOUT_S, self._cancel_p25_pending)
        # `r`: the alias on the status line, its target captured
        if widget.state.prompt is not None:
            prompt = self._status_prompt()
            if prompt is None:
                widget.state.cancel_prompt()
            else:
                self._prompt_kind = "p25_alias"
                get_ui_store().update(status_prompt=widget.state.prompt_label())
                unit = isinstance(widget.state.prompt[0], UnitTarget)
                prompt.open(
                    widget.state.prompt[1], history="p25_unit_alias" if unit else "p25_alias"
                )
        widget.refresh()
        if message is not None:
            self.show_status(message)

    def _console_leave(self) -> None:
        self._clear_preview()
        self._blur_command_input()

    def _console_tab(self) -> None:
        if get_ui_store().model.console.autocomplete_visible:
            self._cycle_preview(1)
        else:
            self._open_autocomplete()

    def _console_shift_tab(self) -> bool:
        if not get_ui_store().model.console.autocomplete_visible:
            return False
        self._cycle_preview(-1)
        return True

    def _console_escape(self) -> None:
        if get_ui_store().model.console.autocomplete_visible:
            self._dismiss_autocomplete()
        else:
            self._blur_command_input()

    def _toggle_image_mode(self) -> None:
        store = get_ui_store()
        new_mode = not store.model.image_mode
        store.update(image_mode=new_mode)
        self.show_status(f"Image mode: {'on' if new_mode else 'off'}")

    def _adjust_db_floor(self, direction: int) -> None:
        store = get_ui_store()
        m = store.model
        store.update(db_min=adjusted_db_min(m.db_min, m.db_max, direction))

    def _adjust_db_ceiling(self, direction: int) -> None:
        store = get_ui_store()
        m = store.model
        store.update(db_max=adjusted_db_max(m.db_max, m.db_min, direction))

    def _start_demod_chord(self, title: str, modes: dict[str, str]) -> None:
        self._clear_demod_chord()
        self._chord = (title, modes)
        self._pending_demod_timer = self.set_timer(CHORD_TIMEOUT_S, self._cancel_demod_chord)
        self.show_choices(chord_prompt(title, modes))

    def _status_prompt(self) -> StatusPrompt | None:
        prompt = self._reconciler.get("status-prompt")
        return prompt if isinstance(prompt, StatusPrompt) else None

    def _open_frequency_entry(self) -> None:
        if get_engine().get_focused_device() is None:
            self._show_error("No device")
            return
        prompt = self._status_prompt()
        if prompt is None:
            return
        self._prompt_kind = "frequency"
        get_ui_store().update(status_prompt=FREQUENCY_PROMPT)
        prompt.open()

    def _status_prompt_key(self, event: events.Key) -> None:
        """Every key while the status-line prompt is open: edit, Enter tunes, Escape leaves."""
        prompt = self._status_prompt()
        if prompt is None:
            get_ui_store().update(status_prompt=None)
            return
        if self._prompt_kind == "p25_alias":
            self._p25_alias_key(prompt, event)
            return
        if event.key == "escape":
            prompt.close()
            get_ui_store().update(status_prompt=None)
            self.show_status("Frequency: cancelled")
        elif event.key == "enter":
            text = prompt.close().strip()
            get_ui_store().update(status_prompt=None)
            if text:
                prompt.remember(text)
                self._tune_to_entry(text)
            else:
                self.show_status("Frequency: cancelled")
        else:
            prompt.edit_key(event)

    def _p25_alias_key(self, prompt: StatusPrompt, event: events.Key) -> None:
        """The P25 alias prompt (7.2): Enter names the talkgroup captured at `r` (empty: no alias), Escape cancels."""
        if event.key not in ("enter", "escape"):
            prompt.edit_key(event)
            return
        text = prompt.close().strip()
        get_ui_store().update(status_prompt=None)
        self._prompt_kind = "frequency"
        widget = self._p25_widget()
        if widget is None or widget.state.prompt is None:
            self.show_status("P25: the panel has gone; nothing named")
            return
        if event.key == "escape":
            widget.state.cancel_prompt()
            self.show_status("P25: cancelled")
            return
        if text:
            # a unit's alias kept masked under TSDR_REDACT_UNIT_IDS=1 (9.3), as typed otherwise
            prompt.remember(
                format_alias(text) if isinstance(widget.state.prompt[0], UnitTarget) else text
            )
        self.show_status(widget.state.answer(text))
        widget.refresh()

    def _tune_to_entry(self, text: str) -> None:
        try:
            freq_hz = float(parse_dial(text))
        except ValueError:
            self._show_error(f"Not a frequency: {safe(text)} (MHz, or a k/M/G suffix)")
            return
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            self._show_error("No device")
            return
        try:
            engine.update_device_config(device.device_id, tuned_frequency=freq_hz)
        except SDRException as e:
            self._show_error(safe(str(e)))
            return
        self.show_status(f"Frequency: {freq_mhz(freq_hz)}")

    def _clear_console(self) -> None:
        self.query_one(ConsoleWidget).clear_history()

    def _cycle_panel_edge(self, digit: int) -> None:
        store = get_ui_store()
        layout = store.model.layout
        panel_id = next((pid for d, pid in layout.hotkeys if d == digit), None)
        if panel_id is None:
            return
        ring: tuple[Edge, ...] = ("left", "bottom", "right")
        current = next((e for e in ring if panel_id in getattr(layout, e).panels), None)
        start = ring.index(current) if current is not None else -1
        target = ring[(start + 1) % len(ring)]
        store.move_panel(panel_id, target)
        store.set_panel_active(target, panel_id)

    def _toggle_device_running(self) -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            self._show_error("No device")
            return

        try:
            if device.state == DeviceState.RUNNING:
                engine.set_paused(device.device_id, not device.paused)
                self.show_status(PAUSED_HINT if device.paused else "Resumed")
            else:
                engine.start_device(device.device_id)
                self.show_status("Started")
        except SDRException as e:
            self._show_error(safe(str(e)))
            return

    def _gain_controllable_device(self):
        device = get_engine().get_focused_device()
        if device is None:
            return None
        if not device.device.capabilities.gain_supported:
            self._show_error("Gain locked by device")
            return None
        return device

    def _adjust_gain(self, direction: int) -> None:
        device = self._gain_controllable_device()
        if device is None:
            return

        caps = device.device.capabilities
        lo, hi = caps.gain_range
        new_gain = device.config.rf_gain + direction
        new_gain = max(lo, min(new_gain, hi))
        if new_gain == device.config.rf_gain:
            return

        get_engine().update_device_config(device.device_id, rf_gain=new_gain, enable_agc=False)
        self.show_status(f"Gain: {new_gain:.0f} {caps.gain_unit}")

    def _toggle_agc(self) -> None:
        device = self._gain_controllable_device()
        if device is None:
            return

        new_agc = not device.config.enable_agc
        get_engine().update_device_config(device.device_id, enable_agc=new_agc)
        self.show_status(f"AGC {'on' if new_agc else 'off'}")

    def _adjust_volume(self, direction: int) -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            return

        new_vol = engine.config.audio_volume + direction * 0.05
        new_vol = max(0.0, min(1.0, new_vol))

        engine.update_global_config(audio_volume=new_vol)
        self.show_status(f"Volume: {new_vol:.0%}")

    def _toggle_denoise(self) -> None:
        engine = get_engine()
        want = not engine.config.denoise
        if want and not rnnoise_available():
            self._show_error("Denoise unavailable (RNNoise not supported on this platform)")
            return
        engine.update_global_config(denoise=want)
        self.show_status(f"Denoise {'on' if want else 'off'}")

    def _cycle_dmr_slot(self, *, forward: bool) -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        spec = active_demod_spec(device) if device is not None else None
        if device is None or spec is None or spec.mode.upper() != "DMR":
            self._show_error("Timeslot: DMR only")
            return
        choices = AUDIO_SLOT_CHOICES
        i = choices.index(spec.dmr_slot) if spec.dmr_slot in choices else 0
        choice = choices[(i + (1 if forward else -1)) % len(choices)]
        engine.set_audio_demod(device.device_id, spec.model_copy(update={"dmr_slot": choice}))
        label = {None: "auto (first call heard)", "both": "both (TS1 left, TS2 right)"}
        self.show_status(f"DMR audio: {label.get(choice, f'TS{choice}')}")

    def _adjust_squelch(self, direction: int) -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            return

        audio_pc = device.config.pipelines.get("audio")
        if audio_pc is None:
            self._show_error("No audio demodulator active")
            return

        new_threshold = audio_pc.squelch_threshold_db + direction * SQUELCH_STEP_DB
        new_threshold = max(-100.0, min(0.0, new_threshold))
        engine.update_squelch(
            device.device_id,
            "audio",
            enabled=True,
            threshold_db=new_threshold,
        )
        self.show_status(f"Squelch on, threshold: {new_threshold:.1f} dB")

    def _disable_squelch(self) -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            return

        audio_pc = device.config.pipelines.get("audio")
        if audio_pc is None:
            self._show_error("No audio demodulator active")
            return

        searching = device.config.search is not None
        engine.update_squelch(device.device_id, "audio", enabled=False)
        self.show_status("Squelch off (SEARCH stopped)" if searching else "Squelch off")

    def _quick_add_memory(self) -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            return

        freq = int(device.config.tuned_frequency)
        mode = device.active_mode
        profile = device.demod_profile
        status = device.demod_status
        bandwidth = int(profile.channel_bandwidth) if profile else 12500

        desc = status.description if status and status.description else ""
        # the received name as sent: the description is markup, and its escape may hold a zero-width space (R65-3)
        desc = to_text(desc, "memory").plain.replace(ZERO_WIDTH_SPACE, "") if desc else ""

        if not desc:
            bp = get_bandplan_store().active
            if bp is not None:
                band = find_band_at(bp, freq)
                if band is not None:
                    desc = band.name

        name = f"{desc} {mode}" if desc else f"{freq / 1e6:.3f} {mode}"

        store = get_memory_store()
        spec = current_spec_or_default(device, override_mode=mode)
        memory = store.add(frequency=freq, name=name, spec=spec, bandwidth=bandwidth)
        engine.event_bus.publish(MemoriesChangedEvent(memories=tuple(store.all())))
        self.show_status(f"Memory saved: {safe(f'{memory.name} [{memory.id}]')}")

    def _quick_edit_memory(self) -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            return

        freq = int(device.config.tuned_frequency)
        profile = device.demod_profile
        max_dist = int(profile.channel_bandwidth) if profile else 12500

        store = get_memory_store()
        memory = store.find_nearest(freq, max_dist)
        if memory is None:
            self._show_error("No memory near current frequency")
            return

        spectrum = self.query_one(SpectrumWidget)
        spectrum.start_edit(memory)

    def _quick_remove_memory(self) -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            return

        freq = int(device.config.tuned_frequency)
        profile = device.demod_profile
        max_dist = int(profile.channel_bandwidth) if profile else 12500

        store = get_memory_store()
        memory = store.find_nearest(freq, max_dist)
        if memory is None:
            self._show_error("No memory near current frequency")
            return

        self._pending_delete = memory
        self._pending_delete_timer = self.set_timer(2.0, self._cancel_pending_delete)
        self.show_status(f"Delete '{safe(memory.name)}'? Press y to confirm")

    def _confirm_pending_delete(self) -> None:
        memory = self._pending_delete
        self._clear_pending_delete()
        if memory is None:
            return
        store = get_memory_store()
        store.remove(memory.id)
        engine = get_engine()
        engine.event_bus.publish(MemoriesChangedEvent(memories=tuple(store.all())))
        self.show_status(f"Removed memory: {safe(f'{memory.name} [{memory.id}]')}")

    def _cancel_pending_delete(self) -> None:
        self._clear_pending_delete()
        self.show_status("Cancelled")

    def _clear_pending_delete(self) -> None:
        self._pending_delete = None
        if self._pending_delete_timer is not None:
            self._pending_delete_timer.stop()
            self._pending_delete_timer = None

    def _apply_demod_chord(self, mode: str, title: str = "Demod") -> None:
        engine = get_engine()
        device = engine.get_focused_device()
        if device is None:
            self._show_error("No device focused")
            return

        current = active_demod_spec(device)
        if mode == "OFF" and title == "Decoder" and current is not None and current.decoder:
            # A decoder riding on a mode goes; the mode stays.
            spec = current.model_copy(update={"decoder": None, "sstv_mode": None})
            status = f"{title}: off ({current.mode} stays)"
        elif mode == "OFF":
            engine.stop_audio_output(device.device_id)
            engine.remove_pipeline(device.device_id, "audio")
            self.show_status(f"{title}: off")
            return
        elif mode in AUDIO_DECODERS:
            spec = with_decoder(current, mode, float(device.config.tuned_frequency))
            status = f"{title}: {mode} on {spec.mode}"
        else:
            decoder, sstv_mode = carried_decoder(current, mode)
            spec = DemodSpec(mode=mode, decoder=decoder, sstv_mode=sstv_mode)
            on = f" (+{spec.decoder})" if spec.decoder else ""
            status = f"{title}: {CHORD_LABELS.get(mode, mode)}{on}"

        try:
            engine.set_audio_demod(device.device_id, spec)
        except SDRException as e:
            self._show_error(safe(str(e)))
            return

        self.notify_demod_changed()
        self.show_status(status)

    def _cancel_demod_chord(self) -> None:
        self._clear_demod_chord()
        self.show_status(f"{self._chord[0]}: cancelled")

    def _clear_demod_chord(self) -> None:
        if self._pending_demod_timer is not None:
            self._pending_demod_timer.stop()
            self._pending_demod_timer = None
