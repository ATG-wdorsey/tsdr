"""Declarative keyboard shortcut table.

Single source of truth for app-level shortcuts: ``tui/keyboard.py`` dispatches
from ``BINDINGS`` and the ``keys`` command prints it. ``PLACEHOLDER`` sits here
too, hand-written, so the console caption is edited next to the keys it names.
This module imports nothing from ``tsdr``, so widgets, commands, and tests can
pull it in without cycles.

Dispatch lives in ``KeyboardMixin._run_action``, an exhaustive ``match`` over
``Action``. Mypy flags any member without an arm via ``assert_never``, and
``build_lookup`` rejects any member missing from ``BINDINGS``.

Parameterized key families (digit panel hotkeys, ctrl/alt+digit) are dispatched
by residual matchers in ``keyboard.py``. They appear here as documentation-only
rows: ``action`` is ``None`` and ``keys`` holds a display label.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum
from itertools import groupby

from textual.keys import format_key


class Context(Enum):
    GLOBAL = "global"
    CONSOLE = "console"
    P25_PANEL = "p25-panel"  # the P25 panel has the keyboard's focus (Tab)


class Action(StrEnum):
    """Stable action ids; the future user-override layer remaps action -> keys."""

    TUNE_DOWN = "tune.down"
    TUNE_UP = "tune.up"
    TUNE_DOWN_COARSE = "tune.down-coarse"
    TUNE_UP_COARSE = "tune.up-coarse"
    TUNE_DOWN_FINE = "tune.down-fine"
    TUNE_UP_FINE = "tune.up-fine"
    TUNE_TARGET_PREV = "tune.target-prev"
    TUNE_TARGET_NEXT = "tune.target-next"
    TUNE_STEP_NEXT = "tune.step-next"
    TUNE_STEP_PREV = "tune.step-prev"
    TUNE_MODE_TOGGLE = "tune.mode-toggle"
    LO_OFFSET_BELOW = "tune.lo-below"
    LO_OFFSET_ABOVE = "tune.lo-above"
    SEARCH_TOGGLE = "search.toggle"
    SEARCH_LOCKOUT = "search.lockout"
    SEARCH_LOCKOUT_SAVE = "search.lockout-save"
    SEARCH_UNLOCK = "search.unlock"
    SEARCH_VSQ = "search.vsq"
    SEARCH_EDGE_LOW = "search.edge-low"
    SEARCH_EDGE_HIGH = "search.edge-high"
    BANDWIDTH_UP = "bandwidth.up"
    BANDWIDTH_DOWN = "bandwidth.down"
    BANDWIDTH_UP_FINE = "bandwidth.up-fine"
    BANDWIDTH_DOWN_FINE = "bandwidth.down-fine"
    GAIN_DOWN = "gain.down"
    GAIN_UP = "gain.up"
    GAIN_AGC = "gain.agc"
    SQUELCH_DOWN = "squelch.down"
    SQUELCH_UP = "squelch.up"
    SQUELCH_OFF = "squelch.off"
    VOLUME_UP = "volume.up"
    VOLUME_DOWN = "volume.down"
    AUDIO_DENOISE = "audio.denoise"
    DMR_SLOT_NEXT = "audio.dmr-slot-next"
    DMR_SLOT_PREV = "audio.dmr-slot-prev"
    DEVICE_TOGGLE = "device.toggle"
    DEMOD_CHORD = "demod.chord"
    DECODER_CHORD = "decoder.chord"
    FREQUENCY_ENTRY = "frequency.entry"
    DISPLAY_IMAGE = "display.image"
    DISPLAY_SPAN_IN = "display.span-in"
    DISPLAY_SPAN_OUT = "display.span-out"
    DISPLAY_FLOOR_UP = "display.floor-up"
    DISPLAY_FLOOR_DOWN = "display.floor-down"
    DISPLAY_CEILING_UP = "display.ceiling-up"
    DISPLAY_CEILING_DOWN = "display.ceiling-down"
    DISPLAY_CENTER_ON_DIAL = "display.center-on-dial"
    MEMORY_ADD = "memory.add"
    MEMORY_EDIT = "memory.edit"
    MEMORY_REMOVE = "memory.remove"
    PANEL_KEYS = "panel.keys"
    PANEL_FOCUS = "panel.focus"
    CONSOLE_FOCUS = "console.focus"
    CONSOLE_LEAVE = "console.leave"
    CONSOLE_TAB = "console.tab"
    CONSOLE_TAB_BACK = "console.tab-back"
    CONSOLE_ESCAPE = "console.escape"
    CONSOLE_HISTORY_PREV = "console.history-prev"
    CONSOLE_HISTORY_NEXT = "console.history-next"
    CONSOLE_SEARCH = "console.search"
    CONSOLE_CLEAR = "console.clear"
    P25_LEAVE = "p25.leave"
    P25_BACK = "p25.back"
    P25_UP = "p25.up"
    P25_DOWN = "p25.down"
    P25_PAGE_UP = "p25.page-up"
    P25_PAGE_DOWN = "p25.page-down"
    P25_HOME = "p25.home"
    P25_END = "p25.end"
    P25_VIEW_PREV = "p25.view-prev"
    P25_VIEW_NEXT = "p25.view-next"
    P25_FOLLOW = "p25.follow"
    P25_ENTER = "p25.enter"
    P25_FOLLOW_ALL = "p25.follow-all"
    P25_FOLLOW_NONE = "p25.follow-none"
    P25_FOLLOW_NEW = "p25.follow-new"
    P25_RESCAN = "p25.rescan"
    P25_PRIORITY = "p25.priority"
    P25_SORT = "p25.sort"
    P25_SCOPE = "p25.scope"
    P25_ALIAS = "p25.alias"
    P25_DELETE = "p25.delete"


@dataclass(frozen=True)
class Binding:
    action: Action | None  # None = documented only; `keys` then holds a display label
    keys: tuple[str, ...]
    context: Context
    category: str
    description: str


TUNING = "Tuning"
SEARCH = "Search"
RECEPTION = "Reception"
DISPLAY = "Display"
MEMORIES = "Memories & panels"
CONSOLE = "Console"
CONSOLE_FOCUSED = "Console (input focused)"
P25_FOCUSED = "P25 panel (focused: Tab)"

# Second keystroke of the `d` chord; drives keyboard.py dispatch and the description below.
DEMOD_CHORD_MODES = {
    "w": "WFM",
    "n": "NFM",
    "a": "AM",
    "u": "USB",
    "l": "LSB",
    "c": "CW",
    "o": "OFF",
}


# Second keystroke of the `D` chord: protocol decoders. Each key is a letter (or digit) of the
# decoder's name, so the prompt can show it in place.
DECODER_CHORD_MODES = {
    "a": "ADSB",
    "b": "DAB",
    "c": "ACARS",
    "d": "DMR",
    "f": "FLEX",
    "k": "FSK",
    "n": "NAVTEX",
    "p": "APRS",
    "r": "RTTY",
    "s": "SSTV",
    "t": "TETRA",
    "4": "FT4",
    "5": "P25",
    "8": "FT8",
    "o": "OFF",
}

# Names shown in the chord prompts where they differ from the mode name.
CHORD_LABELS = {"ADSB": "ADS-B"}

_CHORD_KEY_STYLE = "bold yellow"


def chord_choice(key: str, mode: str) -> str:
    """One prompt entry: the name in lower case with its key letter upper case and bright.

    A key that is not in the name is shown before it.
    """
    label = CHORD_LABELS.get(mode, mode).lower()
    at = label.find(key.lower())
    if at < 0:
        return f"[{_CHORD_KEY_STYLE}]{key.upper()}[/] {label}"
    return f"{label[:at]}[{_CHORD_KEY_STYLE}]{label[at].upper()}[/]{label[at + 1 :]}"


def chord_prompt(title: str, modes: dict[str, str]) -> str:
    """Markup prompting for a chord's second key."""
    return f"{title}: " + "  ".join(chord_choice(k, m) for k, m in modes.items())


def _chord_description(what: str, modes: dict[str, str]) -> str:
    choices = ", ".join(f"{k} {CHORD_LABELS.get(m, m)}" for k, m in modes.items())
    return f"Switch {what}: then {choices}"


def _section(
    context: Context,
    category: str,
    *rows: tuple[Action | None, tuple[str, ...], str],
) -> tuple[Binding, ...]:
    """Build one contiguous run of bindings sharing a context and category."""
    return tuple(Binding(a, k, context, category, d) for a, k, d in rows)


BINDINGS: tuple[Binding, ...] = (
    *_section(
        Context.GLOBAL,
        TUNING,
        (Action.FREQUENCY_ENTRY, ("f",), "Type a frequency on the status line (MHz, or k/M/G)"),
        (Action.TUNE_DOWN, ("left",), "Tune down one step"),
        (Action.TUNE_UP, ("right",), "Tune up one step"),
        (Action.TUNE_DOWN_COARSE, ("shift+left",), "Tune down one coarse step"),
        (Action.TUNE_UP_COARSE, ("shift+right",), "Tune up one coarse step"),
        (Action.TUNE_DOWN_FINE, ("alt+left", "ctrl+left"), "Tune down one fine step"),
        (Action.TUNE_UP_FINE, ("alt+right", "ctrl+right"), "Tune up one fine step"),
        (
            Action.TUNE_TARGET_PREV,
            ("left_square_bracket",),
            "Jump to the previous signal or memory in the captured band "
            "(while SEARCH runs: signal in its range, SEARCH keeps running)",
        ),
        (
            Action.TUNE_TARGET_NEXT,
            ("right_square_bracket",),
            "Jump to the next signal or memory in the captured band "
            "(while SEARCH runs: signal in its range, SEARCH keeps running)",
        ),
        (Action.TUNE_STEP_NEXT, ("s",), "Cycle the tuning step size forward"),
        (Action.TUNE_STEP_PREV, ("S",), "Cycle the tuning step size backward"),
        (
            Action.TUNE_MODE_TOGGLE,
            ("c",),
            "Toggle center and free tuning (while P25 runs: center the capture on its site)",
        ),
        (Action.LO_OFFSET_BELOW, ("o",), "Put the LO below the dial (again: no offset)"),
        (Action.LO_OFFSET_ABOVE, ("O",), "Put the LO above the dial (again: no offset)"),
        (None, ("Ctrl+1-9",), "Recall a band-stack slot"),
        (None, ("Ctrl+0",), "Swap the A/B band stack"),
    ),
    *_section(
        Context.GLOBAL,
        SEARCH,
        (Action.SEARCH_TOGGLE, ("slash",), "Start / stop SEARCH for active channels in the band"),
        (Action.SEARCH_EDGE_LOW, ("left_curly_bracket",), "Put SEARCH's lower edge at the dial"),
        (Action.SEARCH_EDGE_HIGH, ("right_curly_bracket",), "Put SEARCH's upper edge at the dial"),
        (Action.SEARCH_LOCKOUT, ("x",), "Lock out the current channel for this session"),
        (
            Action.SEARCH_LOCKOUT_SAVE,
            ("X",),
            "Lock out the current channel for good (a memory tagged lockout)",
        ),
        (
            Action.SEARCH_UNLOCK,
            ("ctrl+x",),
            "Unlock the current channel, or else drop all session lockouts",
        ),
        (Action.SEARCH_VSQ, ("v",), "VSQ on / off: SEARCH skips transmissions without speech"),
    ),
    *_section(
        Context.GLOBAL,
        RECEPTION,
        (Action.BANDWIDTH_UP, ("up",), "Increase channel bandwidth"),
        (Action.BANDWIDTH_DOWN, ("down",), "Decrease channel bandwidth"),
        (Action.BANDWIDTH_UP_FINE, ("alt+up", "ctrl+up"), "Increase channel bandwidth finely"),
        (
            Action.BANDWIDTH_DOWN_FINE,
            ("alt+down", "ctrl+down"),
            "Decrease channel bandwidth finely",
        ),
        (Action.GAIN_DOWN, ("g",), "Decrease RF gain"),
        (Action.GAIN_UP, ("G",), "Increase RF gain"),
        (Action.GAIN_AGC, ("ctrl+g",), "Toggle AGC"),
        (Action.SQUELCH_DOWN, ("u",), "Lower the squelch threshold"),
        (Action.SQUELCH_UP, ("U",), "Raise the squelch threshold"),
        (Action.SQUELCH_OFF, ("ctrl+u",), "Disable squelch"),
        (Action.VOLUME_UP, ("shift+up",), "Increase volume"),
        (Action.VOLUME_DOWN, ("shift+down",), "Decrease volume"),
        (Action.AUDIO_DENOISE, ("n",), "Toggle RNNoise denoising"),
        (
            Action.DEVICE_TOGGLE,
            ("space",),
            "Pause / resume the focused radio (starts it when stopped; `stop` stops it)",
        ),
        (Action.DEMOD_CHORD, ("d",), _chord_description("demodulator", DEMOD_CHORD_MODES)),
        (Action.DECODER_CHORD, ("D",), _chord_description("decoder", DECODER_CHORD_MODES)),
        (Action.DMR_SLOT_NEXT, ("t",), "DMR: the timeslot heard, auto > TS1 > TS2 > both (L/R)"),
        (Action.DMR_SLOT_PREV, ("T",), "DMR: the timeslot heard, the other way"),
    ),
    *_section(
        Context.GLOBAL,
        DISPLAY,
        (Action.DISPLAY_IMAGE, ("i",), "Toggle image mode"),
        (Action.DISPLAY_SPAN_IN, ("k",), "Narrow the spectrum span"),
        (Action.DISPLAY_SPAN_OUT, ("j",), "Widen the spectrum span"),
        (Action.DISPLAY_FLOOR_UP, ("h",), "Raise the noise floor (spectrum dB minimum)"),
        (Action.DISPLAY_FLOOR_DOWN, ("l",), "Lower the noise floor (spectrum dB minimum)"),
        (Action.DISPLAY_CEILING_UP, ("H",), "Raise the ceiling (spectrum dB maximum)"),
        (Action.DISPLAY_CEILING_DOWN, ("L",), "Lower the ceiling (spectrum dB maximum)"),
        (Action.DISPLAY_CENTER_ON_DIAL, ("C",), "Re-center a panned view on the dial"),
    ),
    *_section(
        Context.GLOBAL,
        MEMORIES,
        (Action.MEMORY_ADD, ("m",), "Save a memory at the current frequency"),
        (Action.MEMORY_EDIT, ("M",), "Edit the nearest memory"),
        (Action.MEMORY_REMOVE, ("ctrl+m",), "Delete the nearest memory (press y to confirm)"),
        (None, ("1-9",), "Toggle the dockable panel mapped to that key"),
        (Action.PANEL_KEYS, ("question_mark",), "Show / hide this list of keys"),
        (
            Action.PANEL_FOCUS,
            ("tab",),
            "Give the decoder's panel the keys (P25: its views and choices); Tab or Esc returns them",
        ),
        (None, ("Alt+1-9",), "Move the mapped panel to the next edge (left, bottom, right)"),
    ),
    *_section(
        Context.GLOBAL,
        CONSOLE,
        (Action.CONSOLE_FOCUS, ("grave_accent",), "Focus the command console"),
    ),
    *_section(
        Context.CONSOLE,
        CONSOLE_FOCUSED,
        (Action.CONSOLE_LEAVE, ("grave_accent",), "Return focus to the spectrum"),
        (Action.CONSOLE_TAB, ("tab",), "Open or cycle the autocomplete menu"),
        (Action.CONSOLE_TAB_BACK, ("shift+tab",), "Cycle the autocomplete menu backward"),
        (
            Action.CONSOLE_ESCAPE,
            ("escape",),
            "Dismiss autocomplete, or return focus to the spectrum",
        ),
        (Action.CONSOLE_HISTORY_PREV, ("up", "ctrl+p"), "Previous history entry"),
        (Action.CONSOLE_HISTORY_NEXT, ("down", "ctrl+n"), "Next history entry"),
        (Action.CONSOLE_SEARCH, ("ctrl+r",), "Search history"),
        (Action.CONSOLE_CLEAR, ("ctrl+l",), "Clear the console"),
    ),
    *_section(
        Context.P25_PANEL,
        P25_FOCUSED,
        (Action.P25_LEAVE, ("tab",), "Give the keys back to the spectrum"),
        (
            Action.P25_BACK,
            ("escape",),
            "The systems view: back from a system's sites; elsewhere give the keys back",
        ),
        (Action.P25_UP, ("up", "k"), "Cursor up a row"),
        (Action.P25_DOWN, ("down", "j"), "Cursor down a row"),
        (Action.P25_PAGE_UP, ("pageup",), "Cursor up a page"),
        (Action.P25_PAGE_DOWN, ("pagedown",), "Cursor down a page"),
        (Action.P25_HOME, ("home",), "Cursor to the first row"),
        (Action.P25_END, ("end",), "Cursor to the last row"),
        (
            Action.P25_VIEW_PREV,
            ("left",),
            "Previous view: active channels, talkgroups, call log, units, systems",
        ),
        (Action.P25_VIEW_NEXT, ("right",), "Next view"),
        (
            Action.P25_FOLLOW,
            ("space",),
            "Follow the cursor row's talkgroup, or stop; the units view: watch the unit",
        ),
        (
            Action.P25_ENTER,
            ("enter",),
            "As space; the systems view: open the system, or choose the site (the radio tunes to it)",
        ),
        (Action.P25_FOLLOW_ALL, ("a",), "Follow every talkgroup heard (y to confirm)"),
        (Action.P25_FOLLOW_NONE, ("n",), "Follow none (y to confirm)"),
        (Action.P25_FOLLOW_NEW, ("N",), "Whether newly heard talkgroups are followed"),
        (
            Action.P25_RESCAN,
            ("e",),
            "Look again at the talkgroup's next encrypted call (its keys kept)",
        ),
        (
            Action.P25_PRIORITY,
            ("p",),
            "The priority talkgroup: its calls take the second channel at once (p again: none)",
        ),
        (Action.P25_SORT, ("s",), "Sort the talkgroups by number or by last heard"),
        (Action.P25_SCOPE, ("t",), "Talkgroups: this NAC's, or the whole system's"),
        (Action.P25_ALIAS, ("r",), "Name the talkgroup or unit: an alias (empty: none)"),
        (
            Action.P25_DELETE,
            ("delete",),
            "Delete the talkgroup, unit, site or system: forget it (y to confirm)",
        ),
    ),
)

# While the P25 panel has the keys, these global ones still work; any other key shows a hint.
P25_PANEL_PASSTHROUGH = frozenset(
    {
        Action.VOLUME_UP,
        Action.VOLUME_DOWN,
        Action.CONSOLE_FOCUS,
        Action.PANEL_KEYS,
    }
)

# Hand-curated typography, not derivable from BINDINGS. Re-check when those keys change.
PLACEHOLDER = (
    " ` console  space pause  f freq  ←→ tune  ↑↓ bw  dD demod  gG gain"
    "  ⇧↕ vol  1-9 panel  mM^m mem  kj span  hl/HL db  i image"
)


# What still works while the focused radio is paused: resuming, the console, the panels,
# and the display's own keys (the frozen spectrum can be zoomed and scaled).
PAUSE_ALLOWED = frozenset(
    {
        Action.DEVICE_TOGGLE,
        Action.CONSOLE_FOCUS,
        Action.PANEL_KEYS,
        Action.DISPLAY_IMAGE,
        Action.DISPLAY_SPAN_IN,
        Action.DISPLAY_SPAN_OUT,
        Action.DISPLAY_FLOOR_UP,
        Action.DISPLAY_FLOOR_DOWN,
        Action.DISPLAY_CEILING_UP,
        Action.DISPLAY_CEILING_DOWN,
        Action.DISPLAY_CENTER_ON_DIAL,
    }
)


def build_lookup() -> dict[tuple[Context, str], Action]:
    """Expand key synonyms into a dispatch map; reject duplicates and gaps."""
    actions = [b.action for b in BINDINGS if b.action is not None]
    if len(set(actions)) != len(actions):
        raise ValueError("duplicate action in bindings")
    missing = set(Action) - set(actions)
    if missing:
        raise ValueError(f"actions missing from bindings: {sorted(m.value for m in missing)}")
    runs = [category for category, _ in groupby(b.category for b in BINDINGS)]
    if len(runs) != len(set(runs)):
        raise ValueError("bindings of one category must be contiguous")
    lookup: dict[tuple[Context, str], Action] = {}
    for binding in BINDINGS:
        if binding.action is None:
            continue
        for key in binding.keys:
            entry = (binding.context, key)
            if entry in lookup:
                raise ValueError(
                    f"duplicate binding for {key!r} in {binding.context.value}: "
                    f"{lookup[entry]} and {binding.action}"
                )
            lookup[entry] = binding.action
    return lookup


def _display_key(key: str) -> str:
    *mods, base = key.split("+")
    # s and S are distinct bindings, so bare letters keep their case.
    base = base.upper() if mods and len(base) == 1 else format_key(base)
    return "+".join([*(m.capitalize() for m in mods), base])


def format_keys(binding: Binding) -> str:
    """Human-readable key label for help output."""
    if binding.action is None:
        return " / ".join(binding.keys)
    return " / ".join(_display_key(k) for k in binding.keys)
