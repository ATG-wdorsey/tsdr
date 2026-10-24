"""The P25 panel's logic, without Textual: the rows of each view, the cursor's key,
what a key acts on, the confirmation pending. The widget (`p25_widget.py`) renders it; the keyboard calls it.

- **The cursor holds a row's key, never an index:** rows come and go and reorder under it. When its row has gone, it
  shows the row now at its place, and the next action key does nothing but take that row (Table E).
- **Every key carries its system,** so an equal number on another system never takes the cursor, and a key press acts
  on the target taken when it was pressed: `a`/`n` capture the system for their `y` (D3).
- **Tab re-anchors** the cursor on the row shown (D4).
- **Rows fit the view's width:** columns by priority, the lowest dropped first; the cursor row in full on the detail
  line.
"""

from __future__ import annotations

import time
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, overload

from rich.cells import cell_len
from rich.text import Text

from tsdr.radio.decoders.p25 import activity_log, placement, systems, voice
from tsdr.radio.decoders.p25 import store as p25store
from tsdr.radio.decoders.p25.decoder import P25Channel, P25LogEntry, P25Snapshot, rate_text
from tsdr.radio.decoders.p25.units import format_alias, format_unit
from tsdr.tui.markup import escape

VIEWS = ("channels", "talkgroups", "log", "units", "systems")
TITLES = {
    "channels": "CHANNELS",
    "talkgroups": "TALKGROUPS",
    "log": "CALL LOG",
    "units": "UNITS",
    "systems": "SYSTEMS",
}
# The systems view's keys (DESIGN-M4c section 7): any other key there says them and does nothing else (12.16b)
SYSTEMS_HINT = "P25 systems: ↑↓ rows  Enter open/choose  Del delete  Esc back  ←→ views  Tab leave"
SYSTEMS_IGNORED = frozenset({"space", "a", "n", "N", "e", "p", "r", "s", "t"})
MIN_ROWS = 12
_CACHED = 4096  # the sites rows' caches are cleared past this many entries
CONFIRM_S = 5.0
NAME_MAX = 24  # a name's column at most this wide (in full on the detail line)
ALIAS_MAX = 64
FOLLOWED = "cyan"
# The call log's outcomes as short tags (the legend is in the key list, `?`).
OUTCOME_TAGS = {
    "played": "heard",
    "busy": "busy",
    "not_followed": "off",
    "encrypted": "enc",
    "learned": "learn",
    "muted": "muted",
    "no_voice": "quiet",
    "outside": "out",
    "unknown": "?ch",
    "tdma": "ph2",
}
OUTCOME_LEGEND = (
    ("heard", "followed; its audio played"),
    ("busy", "missed: another call had the one voice channel"),
    ("off", "its talkgroup isn't followed"),
    ("enc", "skipped: its talkgroup's encryption is known"),
    ("learn", "followed muted until its algorithm and key showed"),
    ("muted", "encrypted voice, left before its algorithm showed"),
    ("quiet", "followed; no voice came"),
    ("out", "outside the capture"),
    ("?ch", "its channel's frequency unknown"),
    ("ph2", "a Phase 2 channel"),
)
_SHORT = {
    0x80: "clr",
    0x81: "DES",
    0x83: "DES",
    0x84: "AES",
    0x85: "AES",
    0x88: "AES",
    0x89: "AES",
    0xAA: "ADP",
}


def alg_short(algid: int) -> str:
    return _SHORT.get(algid, f"ALG {algid:02X}")


def alg_name(algid: int) -> str:
    return voice.ALGID_NAMES.get(algid, f"ALG 0x{algid:02X}")


def tg_encryption(row: systems.Talkgroup | None, pending: bool, wide: bool) -> str:
    """A talkgroup's encryption as the talkgroups view shows it (10.1 item 2), first match wins."""
    if pending:
        return "e… look" if wide else "e…"
    if row is None:
        return "?"
    nonclear = [k for k in row.key_list() if k[0] != voice.ALGID_CLEAR]
    if nonclear:
        latest = max(nonclear, key=lambda k: k[2])[0]  # the latest key's algorithm (R49-7)
        text = alg_name(latest) if wide else alg_short(latest)
        if len(nonclear) > 1:
            text = f"{text}, {len(nonclear)} keys" if wide else f"{len(nonclear)} keys"
        if row.seen_clear_voice:
            text += "+clear" if wide else "+clr"
        if row.flag_wrong:
            text += "!"
        return text
    if row.seen_flagged and row.seen_clear_flag:
        return "mixed ?" if wide else "mix?"
    if row.seen_flagged:
        return "ENC ?" if wide else "ENC?"
    if row.seen_clear_flag or row.keys:
        return "clear" if wide else "clr"
    # nothing heard of its encryption: RadioReference's mode, a hint only
    if row.mode in ("DE", "TE"):
        return "ENC (RR)"
    if row.mode in ("De", "Te"):
        return "mix (RR)"
    return "?"


def ago(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.0f}h"


def system_name(system: tuple[int, int], shared_sysid: bool) -> str:
    """SYS 2A1, with the WACN when another retained system has the same system ID (I24)."""
    if shared_sysid:
        return f"WACN {system[0]:05X} SYS {system[1]:03X}"
    return f"SYS {system[1]:03X}"


def key_text(system: tuple[int, int]) -> str:
    """A system's key as the console takes it: BEE00-152."""
    return f"{system[0]:05X}-{system[1]:03X}"


def shown(system: tuple[int, int], name: str | None) -> str:
    """A system as the user knows it: its name and key (DESIGN-M4c 12.11), the key alone without a name. Plain text."""
    return f"{name} {key_text(system)}" if name else key_text(system)


def counts_text(sites: int, talkgroups: int, units: int) -> str:
    """What a system's deletion takes: "15 sites, 729 talkgroups, 412 units"."""
    return ", ".join(
        f"{n} {word}{'s' if n != 1 else ''}"
        for n, word in ((sites, "site"), (talkgroups, "talkgroup"), (units, "unit"))
    )


def site_text(system: tuple[int, int], site: tuple[int, int, int]) -> str:
    """A site of a system as RFSS-site, with its system ID when it isn't the system's (an adjacent site announced with
    another)."""
    sysid, rfss, number = site
    return f"{rfss}-{number}" if sysid == system[1] else f"{sysid:03X}/{rfss}-{number}"


@dataclass(frozen=True)
class Cell:
    text: str  # plain text (escaped when rendered)
    priority: int  # higher stays longer
    align: str = "<"  # "<" or ">"
    width: int = 0  # padded to this many cells (0: its own)
    style: str = ""
    cut: int = 0  # may be cut down to this many cells (with an ellipsis) before any cell is dropped; 0: never


def cut(text: str, cells: int) -> str:
    t = Text(text)
    t.truncate(cells, overflow="ellipsis")
    plain: str = t.plain
    return plain


def fit(cells: list[Cell], width: int) -> str:
    """The cells that fit `width` (one space between), the lowest priority dropped first, in their order."""
    cells = list(cells)
    kept = list(range(len(cells)))
    # each cell's width measured once (a page's rows are fitted at every refresh), again only when it is cut
    sizes = [max(int(cell_len(c.text)), c.width) for c in cells]

    def size(idx: list[int]) -> int:
        return sum(sizes[i] for i in idx) + max(0, len(idx) - 1)

    for i in sorted((i for i in kept if cells[i].cut), key=lambda i: cells[i].priority):
        over = size(kept) - width
        if over <= 0:
            break
        c = cells[i]
        room = max(c.cut, sizes[i] - over)
        cells[i] = c = replace(c, text=cut(c.text, room), width=min(c.width, room))
        sizes[i] = max(int(cell_len(c.text)), c.width)
    for i in sorted(kept, key=lambda i: cells[i].priority):
        if size(kept) <= width:
            break
        kept.remove(i)
    parts = []
    for i in kept:
        c = cells[i]
        pad = max(0, c.width - cell_len(c.text))
        text = escape(c.text)
        text = (" " * pad + text) if c.align == ">" else (text + " " * pad)
        parts.append(f"[{c.style}]{text}[/{c.style}]" if c.style else text)
    line = " ".join(parts)
    return line


@dataclass(frozen=True)
class Target:
    """What a row's key acts on: a talkgroup of a system."""

    system: tuple[int, int] | None
    group: int

    def label(self) -> str:
        return f"TG {self.group}"


@dataclass(frozen=True)
class UnitTarget:
    """What a units view row's key acts on: a unit of a system (9.2)."""

    system: tuple[int, int] | None
    unit: int

    def label(self) -> str:
        return f"unit {format_unit(self.system, self.unit)}"


@dataclass(frozen=True)
class SystemTarget:
    """What a systems row's key acts on: the system (DESIGN-M4c section 7)."""

    system: tuple[int, int] | None
    name: str | None = None

    def label(self) -> str:
        assert self.system is not None
        return shown(self.system, self.name)


@dataclass(frozen=True)
class SiteTarget:
    """What a sites row's key acts on: a site of the system open (section 7)."""

    system: tuple[int, int] | None
    site: tuple[int, int, int]
    name: str | None = None

    def label(self) -> str:
        assert self.system is not None
        return f"site {site_text(self.system, self.site)}" + (
            f" ({self.name})" if self.name else ""
        )


AnyTarget = Target | UnitTarget | SystemTarget | SiteTarget


@dataclass(frozen=True)
class DeviceFacts:
    """The focused device as it is at a refresh (R101-1): what the systems view judges sites by, the device Enter acts
    on (`choose_site` reads the same). Read by the widget from the engine; the decoder's snapshot isn't renewed while
    its device is paused, and after a focus change it is the other device's until the new one's first."""

    device_id: str
    sample_rate: float
    zero_if: bool
    movable: bool  # its capture can move: a controllable tuner without a server's spectrum
    # the clock and what its decoder decodes now, as `choose_site` reads them (R102-1): the dial's 24 hours and the
    # channels heard that `Site.plan` adds for the site decoded
    now: float = 0.0
    decoded_system: tuple[int, int] | None = None
    decoded_site: tuple[int, int, int] | None = None
    site_channels: tuple[int, frozenset[int], frozenset[int]] | None = None


class Rows(Sequence["Row"]):
    """A view's rows, each built when read: a talkgroups view can hold 20,000 (the envelope), of which a refresh reads a
    page (DESIGN-M4b 14: the panel's reads <= 10 ms)."""

    def __init__(
        self,
        ids: Sequence[Any],
        key: Callable[[Any], object],
        make: Callable[[Any], Row],
        find: Callable[[object], int | None] | None = None,
    ) -> None:
        self._ids, self._key, self._make, self._find = ids, key, make, find
        self._built: dict[int, Row] = {}
        self._where: dict[object, int] | None = None

    def __len__(self) -> int:
        return len(self._ids)

    @overload
    def __getitem__(self, i: int) -> Row: ...

    @overload
    def __getitem__(self, i: slice) -> list[Row]: ...

    def __getitem__(self, i: int | slice) -> Row | list[Row]:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self._ids)))]
        if i < 0:
            i += len(self._ids)
        if not 0 <= i < len(self._ids):
            raise IndexError(i)
        row = self._built.get(i)
        if row is None:
            row = self._built[i] = self._make(self._ids[i])
        return row

    def index_of(self, key: object) -> int | None:
        if self._find is not None:
            return self._find(key)
        if self._where is None:
            self._where = {self._key(x): i for i, x in enumerate(self._ids)}
        return self._where.get(key)


def index_of(rows: Sequence[Row], key: object) -> int | None:
    """Where the row with `key` is, or None."""
    if isinstance(rows, Rows):
        return rows.index_of(key)
    return next((i for i, r in enumerate(rows) if r.key == key), None)


@dataclass(frozen=True)
class Row:
    key: object
    target: AnyTarget
    followed: bool  # its call chosen, or its unit watched (the row's color)
    build: Callable[[int], str]  # its line at a width
    detail: Callable[[], str]  # the detail line, for the cursor row


def fit_remedy(snap: P25Snapshot, wide: bool) -> str:
    """What to do when the site's channels don't all fit the capture (DESIGN-M4c R88-5, 12.12): `c` when a center at the
    rate holds them (review 56, R56-5; R95-3); `p25 fit` and the rate it would set only when that holds more; else the
    missing setting, or the radio's maximum; "" when they fit."""
    fit = snap.fit
    if fit is None:
        return ""
    if fit.fits_now:
        return "press c to center the capture on the site" if wide else "c: center on the site"
    if fit.more and fit.center is not None:
        rate = f"{fit.rate / 1e6:g}"
        return (
            f"center {fit.center / 1e6:.1f}, {rate} MS/s (p25 fit)"
            if wide
            else f"p25 fit: {fit.center / 1e6:.1f}, {rate} MS/s"
        )
    needs = f"it needs {rate_text(fit.need)} MS/s"
    if fit.short == "no max_sample_rate":
        return (
            f"{needs}: config --max-sample-rate lets p25 fit raise it"
            if wide
            else "set config --max-sample-rate"
        )
    return f"{needs}: the radio's maximum" if wide else "the radio's maximum"


class P25PanelState:
    def __init__(self) -> None:
        self.snapshot: P25Snapshot | None = None
        self.view = 0
        self.focused = False
        self._key: object | None = None  # the cursor's row key
        self._index = 0  # where that key was last found
        self.sort_heard = False
        self.whole_system = False  # `t`: the talkgroups of the whole system, not this NAC's
        # a confirmation: (True for all, False for none, captured system, when), or ("delete", captured target, when)
        self.pending: tuple[object, object, float] | None = None
        # `r`: the target captured and the alias it had (Table E)
        self.prompt: tuple[Target | UnitTarget, str] | None = None
        # the systems view: the system whose sites rows show (None: the systems rows), kept across the other views until
        # Esc (12.16d); a site chosen by Enter, for the keyboard to apply to its device (section 6)
        self.open: tuple[int, int] | None = None
        self.choose: tuple[tuple[int, int], tuple[int, int, int]] | None = None
        # the sites rows' reads kept between refreshes (DESIGN-M4c section 7: <= 10 ms at 2,000 sites): a system's
        # name column by its sites' version; each site's "would hold" and line by everything they're made from
        # (the table, its sites' version, the width): a table made again under the same key starts its version again
        # (R101-3)
        self._site_names: dict[tuple[int, int], tuple[systems.SystemState, int, int]] = {}
        self.device: DeviceFacts | None = (
            None  # the focused device's facts, set by the widget at each refresh (R101-1)
        )
        self._held: dict[tuple, str] = {}
        self._site_lines: dict[tuple, str] = {}
        self.width = 42
        self.shown = MIN_ROWS
        self._alerted: set[int] = set()  # calls already announced outside the capture
        self._busy_said = False  # the database's busy delay announced
        self.channel_snr: dict[
            int, float
        ] = {}  # the active channels' C/N by granted frequency (the stats stage)

    # --- the decoder's state ---

    def update(self, snapshot: P25Snapshot) -> None:
        self.snapshot = snapshot

    @property
    def system(self) -> tuple[int, int] | None:
        snap = self.snapshot
        if snap is None or snap.wacn is None or snap.sysid is None:
            return None
        return (snap.wacn, snap.sysid)

    def shown_system(self) -> tuple[int, int] | None:
        """The system the view shows, which `a`, `n` and `N` act on: the talkgroups view's is its NAC's when no
        broadcast has named one (3.1b)."""
        if VIEWS[self.view] in ("talkgroups", "units"):
            return self.nac_system()[0]
        return self.system

    def watched(self) -> int:
        """How many units of the shown system are watched (the header: 9.2)."""
        state = self._state(self.shown_system())
        return len(state.watched()) if state is not None else 0

    def follow_new(self) -> bool | None:
        """`new:` in the header: the shown system's setting for newly heard talkgroups, the one `N` toggles (review 53,
        R53-5); None when no system is shown."""
        system = self.shown_system()
        state = systems.get(*system) if system is not None else None
        return None if state is None else state.follow_new

    def priority(self) -> int | None:
        """The shown system's priority talkgroup, which the header names (section 8); None when it has none."""
        system = self.shown_system()
        state = systems.get(*system) if system is not None else None
        return None if state is None else state.priority

    def _is_priority(self, system: tuple[int, int] | None, group: int) -> bool:
        state = self._state(system)
        return state is not None and state.priority == group

    def nac_system(self) -> tuple[tuple[int, int] | None, str | None]:
        """The system the talkgroups view shows (3.1b): the current one, else the one known system whose control
        channels used the channel's NAC (heard, or an imported site's: DESIGN-M4c S4); else None and why."""
        system = self.system
        if system is not None:
            return system, None
        snap = self.snapshot
        if snap is None or snap.nac is None:
            return None, "No P25 signal"
        users = [s.key for s in systems.known() if s.uses_nac(snap.nac)]
        if len(users) == 1:
            return users[0], None
        if not users:
            return None, f"No system known for NAC {snap.nac:03X}"
        shared = len({k[1] for k in users}) < len(users)
        names = " and ".join(system_name(k, shared).removeprefix("SYS ") for k in users)
        return None, f"NAC {snap.nac:03X} is used by systems {names}"

    def _shared_sysid(self, system: tuple[int, int]) -> bool:
        """Whether another system the panel shows has this system ID (I24): one with a table, the current one, or one
        the call log names (a system can be shown without a table: while the database loads, or after it failed)."""
        shown = {s.key for s in systems.known()}
        snap = self.snapshot
        if snap is not None:
            shown |= {e.system for e in snap.log if e.system is not None}
        if self.system is not None:
            shown.add(self.system)
        return sum(1 for key in shown if key[1] == system[1]) > 1

    # --- rows ---

    def view_snapshot(self) -> P25Snapshot:
        """What the views draw from: the decoder's latest snapshot, or before its first (P25 turned on a device not
        started, or paused) an empty one: no signal, no system decoded, its time the clock's. The systems view's rows
        come from the registry and the focused device, so they are there all the same (R103-1)."""
        if self.snapshot is not None:
            return self.snapshot
        return P25Snapshot(
            locked=False,
            nac=None,
            wacn=None,
            sysid=None,
            rfss=None,
            site=None,
            tsbk_pct=0.0,
            tsbks=0,
            mbts=0,
            frequency_offset_hz=0.0,
            calls=(),
            adjacent=(),
            time=self.device.now if self.device is not None else time.time(),
        )

    def rows(self) -> Sequence[Row]:
        snap = self.view_snapshot()
        view = VIEWS[self.view]
        if view == "channels":
            return self._channel_rows(snap)
        if view == "talkgroups":
            return self._talkgroup_rows(snap)
        if view == "units":
            return self._unit_rows()
        if view == "systems":
            return self._system_rows(snap) if self.open is None else self._site_rows(snap)
        return self._log_rows(snap)

    def _state(self, system: tuple[int, int] | None) -> systems.SystemState | None:
        return systems.get(*system) if system is not None else None

    def _name(self, system: tuple[int, int] | None, group: int) -> str:
        """The talkgroup's shown name (the alias, else the imported name), or ""."""
        state = self._state(system)
        row = state.get(group) if state is not None else None
        return (row.shown_name or "") if row is not None else ""

    @staticmethod
    def _name_width(names: list[str]) -> int:
        """One name column per view, as wide as its longest name (at most NAME_MAX), so the rows' columns line up;
        none when no row has a name."""
        widest = 0
        for n in names:
            widest = max(widest, len(n) if n.isascii() and n.isprintable() else int(cell_len(n)))
            if widest >= NAME_MAX:
                return NAME_MAX
        return widest

    def store_line(self) -> str | None:
        """The database's state, when there is something to say (Table D): loading, read-only, failed, busy."""
        store = p25store.get()
        return store.header() if store is not None else None

    def _channel_rows(self, snap: P25Snapshot) -> list[Row]:
        system = self.system
        state = self._state(system)
        out, seen, freqs = [], set(), set()
        names = {c.call.group: self._name(system, c.call.group) for c in snap.channels}
        for c in snap.channels:
            if state is not None and state.is_watched(c.call.source):
                # a watched talker's call shows the unit (9.2)
                names[c.call.group] = format_unit(system, c.call.source, named=True)
        name_w = self._name_width(list(names.values()))
        for c in snap.channels:  # newest first: one row per talkgroup, its latest call (39-F1)
            key = (system, c.call.group)
            if key in seen:
                continue
            seen.add(key)
            # a frequency's C/N on its newest row only (a call ended within _ACTIVE_S, and the new one)
            freq = c.call.frequency_hz
            snr = self.channel_snr.get(freq) if freq is not None and freq not in freqs else None
            freqs.add(freq)
            # its talkgroup's choice (Space toggles it); a watched talker shows by its name (9.2)
            followed = state.follows(c.call.group) if state is not None else snap.follow_new
            out.append(
                Row(
                    key,
                    Target(system, c.call.group),
                    followed,
                    partial(
                        self._channel_line, c, snap, snr=snr, name=(names[c.call.group], name_w)
                    ),
                    partial(self._channel_detail, c, snap),
                )
            )
        return out

    def _call_encryption(self, c: P25Channel, snap: P25Snapshot, wide: bool = False) -> str:
        """The type only (10.1 item 8): clr, ENC?, AES, DES, ADP, ALG xx; `?` before a grant gave flags; in full
        words when wide."""
        name = alg_name if wide else alg_short
        heard = snap.following.voice if c.followed and snap.following is not None else None
        if heard is not None and heard.algid is not None:
            return name(heard.algid)
        if c.algid is not None:
            return name(c.algid)
        state = self._state(self.system)
        row = state.get(c.call.group) if state is not None else None
        key = row.latest_key if row is not None else None
        if c.call.encrypted or (heard is not None and heard.encrypted):
            return name(key[0]) if key is not None else ("ENC ?" if wide else "ENC?")
        if c.call.svcopts is None:
            return "?"
        return name(key[0]) + "?" if key is not None else ("clear" if wide else "clr")

    def _channel_line(
        self,
        c: P25Channel,
        snap: P25Snapshot,
        width: int,
        snr: float | None,
        name: tuple[str, int] = ("", 0),
    ) -> str:
        call = c.call
        wide = width >= 60
        freq = f"{call.frequency_hz / 1e6:.4f}" if call.frequency_hz is not None else "unknown"
        cells = [
            Cell("▶" if c.followed else " ", 9),
            Cell(
                "P" if self._is_priority(self.system, call.group) else " ", 9
            ),  # the priority talkgroup (8)
            Cell(freq, 8, width=8),
            Cell(f"TG {call.group}" if wide else str(call.group), 9, width=8 if wide else 5),
            Cell(name[0], 2, width=name[1], cut=4),
            Cell("EMERG" if call.emergency else "", 7, style="bold red"),
            Cell(self._call_encryption(c, snap, wide), 6, width=7 if wide else 4),
            Cell(
                ("SNR " if wide else "") + (f"{snr:.0f}dB" if snr is not None else "-"),
                5,
                ">",
                width=4,
            ),
            Cell(f"{max(0.0, snap.time - call.first_seen):.0f}s", 4, ">", width=3),
            Cell("outside" if c.inside is False else "", 3, style="dim"),
        ]
        return fit([x for x in cells if x.text or x.width], width)

    def _channel_detail(self, c: P25Channel, snap: P25Snapshot) -> str:
        call = c.call
        parts = [f"TG {call.group}"]
        name = self._name(self.system, call.group)
        if name:
            parts.append(escape(name))
        if call.frequency_hz is not None:
            parts.append(
                f"{call.frequency_hz / 1e6:.4f} MHz"
                + (f" slot {call.slot}" if call.slot is not None else "")
            )
        parts.append(self._call_encryption(c, snap))
        if call.source is not None:
            state = self._state(self.system)
            watched = state is not None and state.is_watched(call.source)
            parts.append(
                f"from {escape(format_unit(self.system, call.source, named=True))}"
                + (" (watched)" if watched else "")
            )
        if call.emergency:
            parts.append("[bold red]EMERG[/bold red]")
        if c.inside is False and snap.capture is not None:
            parts.append(
                f"outside the capture ({snap.capture[0] / 1e6:.1f}-{snap.capture[1] / 1e6:.1f})"
            )
        return "  ".join(parts)

    def _talkgroup_rows(self, snap: P25Snapshot) -> Sequence[Row]:
        system, _ = self.nac_system()
        state = self._state(system)
        if state is None:
            return []
        if not self.whole_system and snap.nac is not None:
            groups = state.groups_on(snap.nac)
        else:
            groups = state.groups()
        if self.sort_heard:
            groups.sort(key=lambda g: -(r.last_heard if (r := state.get(g)) is not None else 0.0))
        name_w = state.name_width(lambda s: int(cell_len(s)), NAME_MAX)

        def make(group: int) -> Row:
            # deleted since: shown as a row without data
            r = state.get(group) or systems.Talkgroup(group)
            return Row(
                (system, group),
                Target(system, group),
                state.follows(group),
                partial(self._talkgroup_line, r, state, snap, name_w=name_w),
                partial(self._talkgroup_detail, r, state, snap),
            )

        return Rows(groups, lambda g: (system, g), make)

    def _talkgroup_line(
        self,
        r: systems.Talkgroup,
        state: systems.SystemState,
        snap: P25Snapshot,
        width: int,
        name_w: int = 0,
    ) -> str:
        wide = width >= 60
        heard = ago(max(0.0, snap.time - r.last_heard)) if r.calls else "-"
        cells = [
            Cell("P" if state.priority == r.group else " ", 9),  # the priority talkgroup (8)
            Cell(f"TG {r.group}" if wide else str(r.group), 9, width=8 if wide else 5),
            Cell(r.shown_name or "", 2, width=name_w, cut=4),
            Cell(tg_encryption(r, state.pending(r.group), wide), 8, width=13 if wide else 8),
            Cell(heard + (" ago" if wide and r.calls else ""), 6, ">", width=4),
            Cell(f"{r.calls}" + (" calls" if wide else "x"), 5, ">", width=4),
        ]
        return fit(cells, width)

    def _talkgroup_detail(
        self, r: systems.Talkgroup, state: systems.SystemState, snap: P25Snapshot
    ) -> str:
        parts = [f"TG {r.group}"]
        if r.alias:
            parts.append(escape(r.alias))
        if r.name and r.name != r.alias:
            parts.append(("RR " if r.alias else "") + escape(r.name))
        if r.description:
            parts.append(escape(r.description))
        parts.append("followed" if state.follows(r.group) else "not followed")
        if state.priority == r.group:
            parts.append("the priority talkgroup")
        keys = [
            f"{alg_name(a)} key {k:04X}" + f" {ago(max(0.0, snap.time - t))} ago"
            for a, k, t in r.key_list()
            if a != voice.ALGID_CLEAR
        ]
        if keys:
            parts.append(", ".join(keys))
        elif r.keys:
            parts.append("clear")
        elif r.mode in ("DE", "TE", "De", "Te"):
            parts.append("ENC (RR)" if r.mode.endswith("E") else "mix (RR)")
        if r.mode is not None and r.mode.startswith("T"):
            # a TDMA talkgroup by RadioReference: the grant still decides (R49-8)
            parts.append("ph2 (RR)")
        if r.flag_wrong:
            parts.append("flag wrong: its flagged calls looked at")
        if state.pending(r.group):
            parts.append("rescan pending")
        if r.nacs:
            parts.append("NAC " + ",".join(f"{n:03X}" for n, _ in r.nac_list()))
        if r.category:
            parts.append(escape(r.category))
        return "  ".join(parts)

    def _unit_rows(self) -> Sequence[Row]:
        """Every unit of the shown system: this session's first, then the others, each by ID (9.1)."""
        system, _ = self.nac_system()
        state = self._state(system)
        if state is None:
            return []
        session, others = state.unit_order()
        ids = session + others
        snap = self.snapshot
        now = (
            snap.time if snap is not None else time.time()
        )  # capture time, as the other views' ages

        def make(unit: int) -> Row:
            # deleted since: shown as a row without data
            u = state.unit(unit) or systems.Unit(unit)
            return Row(
                (system, "unit", unit),
                UnitTarget(system, unit),
                u.watch,
                partial(self._unit_line, u, system, now),
                partial(self._unit_detail, u, system, now),
            )

        def find(key: object) -> int | None:
            if not isinstance(key, tuple) or len(key) != 3 or key[:2] != (system, "unit"):
                return None
            unit = key[2]
            for base, part in ((0, session), (len(session), others)):
                i = bisect_left(part, unit)
                if i < len(part) and part[i] == unit:
                    return base + i
            return None

        return Rows(ids, lambda u: (system, "unit", u), make, find)

    @staticmethod
    def _unit_line(u: systems.Unit, system: tuple[int, int] | None, now: float, width: int) -> str:
        wide = width >= 60
        heard = ago(max(0.0, now - u.last_seen)) if u.last_seen is not None else "-"
        cells = [
            Cell(format_unit(system, u.unit), 9, width=8),
            Cell(format_alias(u.alias), 2, width=NAME_MAX if wide else 0, cut=4),
            Cell(
                (f"TG {u.last_group}" if wide else str(u.last_group))
                if u.last_group is not None
                else "",
                6,
                width=8 if wide else 5,
            ),
            Cell(heard + (" ago" if wide and u.last_seen is not None else ""), 6, ">", width=4),
            Cell(f"{u.transmissions}" + (" tx" if wide else "x"), 5, ">", width=4),
        ]
        return fit(cells, width)

    @staticmethod
    def _unit_detail(u: systems.Unit, system: tuple[int, int] | None, now: float) -> str:
        parts = [f"unit {format_unit(system, u.unit)}"]
        if u.alias:
            parts.append(escape(format_alias(u.alias)))
        parts.append("watched" if u.watch else "not watched")
        if u.last_group is not None:
            parts.append(f"talked on TG {u.last_group}")
        if u.last_aff_group is not None:
            parts.append(f"affiliated to TG {u.last_aff_group}")
        if u.last_rfss is not None and u.last_site is not None:
            parts.append(f"site {u.last_rfss}-{u.last_site}")
        if u.last_seen is not None:
            parts.append(f"seen {ago(max(0.0, now - u.last_seen))} ago")
        else:
            parts.append("never heard")
        parts.append(f"{u.transmissions} transmission{'s' if u.transmissions != 1 else ''}")
        return "  ".join(parts)

    def _log_rows(self, snap: P25Snapshot) -> list[Row]:
        current = self.system
        out = []
        names = {(e.system, e.group): self._name(e.system, e.group) for e in snap.log}
        name_w = self._name_width(list(names.values()))
        for e in reversed(snap.log):
            state = self._state(e.system)
            followed = state.follows(e.group) if state is not None else snap.follow_new
            out.append(
                Row(
                    ("log", e.cid, e.start),
                    Target(e.system, e.group),
                    followed,
                    partial(self._log_line, e, current, name=(names[(e.system, e.group)], name_w)),
                    partial(self._log_detail, e),
                )
            )
        return out

    def _log_line(
        self,
        e: P25LogEntry,
        current: tuple[int, int] | None,
        width: int,
        name: tuple[str, int] = ("", 0),
    ) -> str:
        wide = width >= 60
        other = e.system is not None and e.system != current
        cells = [
            Cell(time.strftime("%H:%M:%S", time.localtime(e.start)), 9, width=8),
            Cell(
                "P" if self._is_priority(e.system, e.group) else " ", 9
            ),  # the priority talkgroup (8)
            Cell(f"TG {e.group}" if wide else str(e.group), 9, width=8 if wide else 5),
            Cell(name[0], 2, width=name[1], cut=4),
            Cell(OUTCOME_TAGS.get(e.outcome, e.outcome), 8, width=5),
            Cell(f"{max(0.0, e.end - e.start):.0f}s", 6, ">", width=3),
            Cell("°" if other else "", 8),  # reserved before the optional columns
            Cell(f"{e.frequency_hz / 1e6:.4f}" if e.frequency_hz is not None else "", 3),
            Cell(
                system_name(e.system, self._shared_sysid(e.system)) if other and e.system else "",
                2,
                style="italic",
            ),
        ]
        return fit([x for x in cells if x.text or x.width], width)

    def _log_detail(self, e: P25LogEntry) -> str:
        parts = [f"TG {e.group}"]
        name = self._name(e.system, e.group)
        if name:
            parts.append(escape(name))
        parts += [time.strftime("%H:%M:%S", time.localtime(e.start)), e.outcome.replace("_", " ")]
        if e.frequency_hz is not None:
            parts.append(f"{e.frequency_hz / 1e6:.4f} MHz")
        if e.algid is not None:
            parts.append(
                alg_name(e.algid)
                + (f" key {e.kid:04X}" if e.kid is not None and e.algid != 0x80 else "")
            )
        if e.ldus:
            parts.append(f"{e.ldus} LDUs")
        if e.system is not None:
            parts.append(system_name(e.system, self._shared_sysid(e.system)))
        return "  ".join(parts)

    def _device(self, snap: P25Snapshot) -> tuple[float, bool, bool]:
        """(rate, zero_if, movable) of the device the view judges: the focused one's as it is (R101-1); the snapshot's
        when none is known (the panel without the app: its tests, the sequence grid)."""
        dev = self.device
        if dev is None:
            return snap.sample_rate, snap.zero_if, snap.capture_movable
        return dev.sample_rate, dev.zero_if, dev.movable

    def _decoded(
        self, snap: P25Snapshot
    ) -> tuple[tuple[int, int] | None, tuple[int, int, int] | None]:
        """(the system, the site) the focused device's decoder decodes now, as `choose_site` reads them (R101-1,
        R102-1); the snapshot's without a device (the panel's tests, the grid)."""
        if self.device is not None:
            return self.device.decoded_system, self.device.decoded_site
        return self.system, snap.site_key

    def _site_channels(
        self, snap: P25Snapshot
    ) -> tuple[int, frozenset[int], frozenset[int]] | None:
        """The decoded site's channels that `Site.plan` adds (`site_channels()`): the decoder's now (R102-1)."""
        return self.device.site_channels if self.device is not None else snap.site_channels

    def _now(self, snap: P25Snapshot) -> float:
        """The clock the view judges by (the dial's 24 hours, the ages): `choose_site`'s (R102-1); the snapshot's
        without a device."""
        return self.device.now if self.device is not None else snap.time

    def _system_rows(self, snap: P25Snapshot) -> Sequence[Row]:
        """The systems rows (DESIGN-M4c section 7): every system known, by name (case ignored), those without one after
        it by key (12.16a); the one decoded now marked by its color. A row's counts are read when it is shown."""
        tables = sorted(
            systems.known(), key=lambda st: (st.name is None, (st.name or "").lower(), st.key)
        )
        current, _ = self._decoded(snap)
        name_w = self._name_width([st.name or "" for st in tables])

        def make(state: systems.SystemState) -> Row:
            return Row(
                ("system", state.key),
                SystemTarget(state.key, state.name),
                state.key == current,
                partial(self._system_line, state, snap, name_w=name_w),
                partial(self._system_detail, state, snap),
            )

        return Rows(tables, lambda st: ("system", st.key), make)

    def _system_line(
        self, state: systems.SystemState, snap: P25Snapshot, width: int, name_w: int = 0
    ) -> str:
        wide = width >= 60
        view = state.site_view()
        heard, imported = view.heard, view.imported
        nacs = ",".join(f"{n:03X}" for n in state.site_nacs())
        last = ago(max(0.0, self._now(snap) - state.last_heard)) if state.last_heard else "-"
        cells = [
            Cell(state.name or "", 8, width=name_w, cut=4),
            Cell(key_text(state.key), 9, width=9),
            Cell(f"{heard}/{imported}" + (" sites" if wide else "s"), 6, ">", width=7),
            Cell(f"{len(state)}" + (" TGs" if wide else "t"), 5, ">", width=5),
            Cell(f"{state.unit_count()}" + (" units" if wide else "u"), 4, ">", width=5),
            Cell(last + (" ago" if wide and state.last_heard else ""), 6, ">", width=4),
            Cell(("NAC " if wide else "") + nacs if nacs else "", 2, cut=7),
        ]
        return fit([x for x in cells if x.text or x.width], width)

    def _system_detail(self, state: systems.SystemState, snap: P25Snapshot) -> str:
        view = state.site_view()
        sites, heard, imported = view.sites, view.heard, view.imported
        parts = [escape(shown(state.key, state.name))]
        if state.key == self._decoded(snap)[0]:
            parts.append("decoded now")
        parts.append(counts_text(len(sites), len(state), state.unit_count()))
        parts.append(f"sites {heard} heard, {imported} imported")
        nacs = state.site_nacs()
        if nacs:
            parts.append("NAC " + ",".join(f"{n:03X}" for n in nacs))
        if state.last_heard:
            parts.append(f"heard {ago(max(0.0, self._now(snap) - state.last_heard))} ago")
        else:
            parts.append("never heard")
        parts.append("Enter: its sites")
        return "  ".join(parts)

    def _site_rows(self, snap: P25Snapshot) -> Sequence[Row]:
        """The open system's sites rows (section 7), by key: its own system ID's first as `p25 sites` lists them; the
        site decoded now marked by its color."""
        system = self.open
        state = self._state(system)
        if system is None or state is None:
            return []
        view = state.site_view()
        sites, keys = view.sites, view.keys
        decoded_system, decoded_site = self._decoded(snap)
        here = decoded_site if system == decoded_system else None
        known = self._site_names.get(system)
        if known is None or known[0] is not state or known[1] != view.version:
            known = self._site_names[system] = (
                state,
                view.version,
                self._name_width([s.name or "" for s in sites]),
            )
        name_w = known[2]

        def make(site: systems.Site) -> Row:
            key = (site.sysid, site.rfss, site.site)
            return Row(
                ("site", system, key),
                SiteTarget(system, key, site.name),
                key == here,
                partial(self._site_line, site, system, snap, name_w=name_w),
                partial(self._site_detail, site, system, snap),
            )

        def find(key: object) -> int | None:
            if not isinstance(key, tuple) or len(key) != 3 or key[:2] != ("site", system):
                return None
            i = bisect_left(keys, key[2])
            return i if i < len(keys) and keys[i] == key[2] else None

        return Rows(sites, lambda s: ("site", system, (s.sysid, s.rfss, s.site)), make, find)

    def would_hold(self, site: systems.Site, system: tuple[int, int], snap: P25Snapshot) -> str:
        """What choosing the site would hold on this device at its rate (section 7): "all", "n of m" (the band's
        channels), "fixed" on a capture that can't move (12.16c), "none" when no center holds its control channel, "-"
        with no control channel known. As `choose_site` places it: `Site.plan`, the decoder's channels heard when it
        decodes the site, and section 5's count (`placement.held_most`)."""
        rate, zero_if, movable = self._device(snap)
        if not movable:
            return "fixed"
        decoded_system, decoded_site = self._decoded(snap)
        here = system == decoded_system and (site.sysid, site.rfss, site.site) == decoded_site
        decoded = self._site_channels(snap) if here else None
        now = self._now(snap)
        recent = site.heard and now - site.last_heard <= systems.RECENT_S
        key = (site, decoded, rate, zero_if, recent)  # what `plan` and the count are made from
        text = self._held.get(key)
        if text is None:
            plan = site.plan(now, decoded)
            held = (
                placement.held_most(plan[0], plan[1], rate, zero_if)
                if plan is not None and rate > 0
                else None
            )
            if plan is None or rate <= 0:
                text = "-"
            elif held is None:
                text = "none"
            else:
                text = "all" if held[0] == held[1] else f"{held[0]} of {held[1]}"
            if len(self._held) > _CACHED:
                self._held.clear()
            self._held[key] = text
        return text

    @staticmethod
    def _bands(site: systems.Site) -> str:
        found = {placement.band_of(f) for f in (*site.control, *site.voice, site.cc_hz or 0)}
        return "/".join(name for name, _, _ in placement.BANDS if name in found)

    def _site_line(
        self,
        site: systems.Site,
        system: tuple[int, int],
        snap: P25Snapshot,
        width: int,
        name_w: int = 0,
    ) -> str:
        hold = self.would_hold(site, system, snap)
        heard = ago(max(0.0, self._now(snap) - site.last_heard)) if site.heard else ""
        key = (site, system, width, name_w, hold, heard)
        line = self._site_lines.get(key)
        if line is None:
            line = self._site_line_made(site, system, width, name_w, hold, heard)
            if len(self._site_lines) > _CACHED:
                self._site_lines.clear()
            self._site_lines[key] = line
        return line

    def _site_line_made(
        self,
        site: systems.Site,
        system: tuple[int, int],
        width: int,
        name_w: int,
        hold: str,
        heard: str,
    ) -> str:
        wide = width >= 60
        nac = f"{site.nac:03X}" if site.nac is not None else ("?" if site.imported else "")
        # the first control channel and how many more (the cursor row's detail line lists them all)
        control = (
            f"{site.control[0] / 1e6:.4f}"
            + (f" +{len(site.control) - 1}" if len(site.control) > 1 else "")
            if site.control
            else (f"{site.cc_hz / 1e6:.4f}" if site.cc_hz else "")
        )
        cells = [
            Cell(site_text(system, (site.sysid, site.rfss, site.site)), 9, width=7),
            Cell(site.name or "", 7, width=name_w, cut=4),
            Cell(("NAC " if wide else "") + nac if nac else "", 5, width=7 if wide else 3),
            Cell(hold if wide or "of" not in hold else hold.replace(" of ", "/"), 8, ">", width=8),
            Cell(heard, 6, ">", width=4),
            Cell(f"{len(site.voice)}" + (" voice" if wide else "v"), 4, ">", width=3),
            Cell(self._bands(site), 4),
            Cell(control, 3, cut=8),
            Cell(site.county or "", 2, cut=4),
        ]
        return fit([x for x in cells if x.text or x.width], width)

    def _site_detail(self, site: systems.Site, system: tuple[int, int], snap: P25Snapshot) -> str:
        key = (site.sysid, site.rfss, site.site)
        parts = [f"site {site_text(system, key)}"]
        for text in (site.name, site.county):
            if text:
                parts.append(escape(text))
        if site.nac is not None:
            parts.append(f"NAC {site.nac:03X}")
        elif site.imported:
            parts.append("NAC ?")
        if site.control:
            parts.append("control " + ";".join(f"{f / 1e6:.4f}" for f in site.control))
        if site.imported:
            parts.append(f"{len(site.voice)} voice channel{'s' if len(site.voice) != 1 else ''}")
        if site.heard:
            heard = f" on {site.cc_hz / 1e6:.4f}" if site.cc_hz else ""
            parts.append(
                f"heard{heard} {ago(max(0.0, self._now(snap) - site.last_heard))} ago"
                + (" (adjacent)" if site.adjacent else "")
            )
        hold = self.would_hold(site, system, snap)
        rate = f"{self._device(snap)[0] / 1e6:g} MS/s"
        parts.append(
            {
                "fixed": "this device's capture can't move",
                "-": "no control channel known",
                "none": f"no center at {rate} holds its control channel",
                "all": f"at {rate} holds all its channels",
            }.get(hold, f"at {rate} holds {hold} of its band's channels")
        )
        if (system, key) == self._decoded(snap):
            parts.append("decoded now")
        parts.append("Enter: choose it")
        return "  ".join(parts)

    # --- the cursor ---

    def cursor(self, rows: Sequence[Row]) -> int | None:
        """The cursor's row: where its key is now; when that row has gone, the row at its last place (the key kept, so
        an action key won't act on another row unasked)."""
        if not rows:
            return None
        i = index_of(rows, self._key) if self._key is not None else None
        if i is not None:
            self._index = i
        else:
            self._index = min(self._index, len(rows) - 1)
            if self._key is None:
                self._key = rows[self._index].key
        return self._index

    def _move(self, rows: Sequence[Row], to: int) -> None:
        if rows:
            self._index = max(0, min(to, len(rows) - 1))
            self._key = rows[self._index].key

    def anchor(self) -> None:
        """D4: the cursor's key becomes the row shown at its place."""
        rows = self.rows()
        i = self.cursor(rows)
        if i is not None:
            self._key = rows[i].key

    def click(self, key: object | None) -> None:
        """A click in the panel: on a row (the key of the row drawn there), the cursor goes to it; elsewhere, or on a
        row since gone, it's re-anchored, as Tab does."""
        rows = self.rows()
        i = index_of(rows, key) if key is not None else None
        if i is not None:
            self._move(rows, i)
        else:
            self.anchor()

    def _target(self) -> tuple[AnyTarget | None, str | None]:
        """The target of an action key: the cursor row's, or None and why (the row has gone: the cursor takes the row
        at its place, for the next key)."""
        target, why, _ = self._target_row()
        return target, why

    def _target_row(self) -> tuple[AnyTarget | None, str | None, Row | None]:
        """`_target`, with the cursor's row (read once per key: R58-5)."""
        rows = self.rows()
        i = self.cursor(rows)
        if i is None:
            return None, "P25: no row here", None
        row = rows[i]
        if row.key != self._key:
            self._key = row.key
            # a label may hold a name from an import: escaped, the status line being markup (R58-3)
            return (
                None,
                f"P25: that row has gone; the cursor is on {escape(row.target.label())} now",
                None,
            )
        if row.target.system is None:
            return None, "P25: that call's system wasn't known", None
        return row.target, None, row

    # --- keys ---

    def key(self, key: str, now: float | None = None) -> str | None:
        """One key while the panel has the keys (Table E); a status line, or None."""
        now = time.monotonic() if now is None else now
        if self.pending is not None:
            what, captured, since = self.pending
            self.pending = None
            if now - since < CONFIRM_S:
                if key != "y":
                    return "P25: cancelled"  # the key does nothing else (R44-8)
                if what == "delete":
                    assert (
                        isinstance(captured, (Target, UnitTarget, SystemTarget, SiteTarget))
                        and captured.system is not None
                    )
                    return self._delete(captured)
                assert isinstance(captured, tuple)
                where = "" if captured == self.system else f" ({self.system_label(captured)})"
                on = bool(what)
                done = (
                    f"P25: following every talkgroup heard, and newly heard ones{where}"
                    if on
                    else f"P25: following none, nor newly heard ones{where}"
                )
                state = self._state(captured)
                watched = len(state.watched()) if state is not None else 0
                if not on and watched:
                    # `none` leaves watch alone (R44-3): said what still plays (the owner, question 3)
                    done += f"; {watched} watched unit{'s' if watched != 1 else ''} still followed"
                return self._apply(captured, lambda st: st.set_all(on), done)
        rows = self.rows()
        if VIEWS[self.view] == "systems" and key in SYSTEMS_IGNORED:
            return (
                SYSTEMS_HINT  # the view's keys only (12.16b): a stray Space can't retune the radio
            )
        match key:
            case "up" | "k":
                self._move(rows, (self.cursor(rows) or 0) - 1)
            case "down" | "j":
                self._move(rows, (self.cursor(rows) or 0) + 1)
            case "pageup":
                self._move(rows, (self.cursor(rows) or 0) - (self.shown - 1))
            case "pagedown":
                self._move(rows, (self.cursor(rows) or 0) + (self.shown - 1))
            case "home":
                self._move(rows, 0)
            case "end":
                self._move(rows, len(rows) - 1)
            case "left" | "right":
                self.view = (self.view + (1 if key == "right" else -1)) % len(VIEWS)
                self._key, self._index = None, 0
                self.cursor(self.rows())
                return f"P25: {TITLES[VIEWS[self.view]].lower()}"
            case "space":
                return self._toggle()
            case "enter":
                return self._enter() if VIEWS[self.view] == "systems" else self._toggle()
            case "e":
                return self._rescan()
            case "p":
                return self._priority()
            case "a" | "n":
                system = self.shown_system()
                if system is None:
                    return "P25: no system yet"
                self.pending = (key == "a", system, now)
                which = "every talkgroup heard" if key == "a" else "none"
                return f"P25: follow {which}? Press y to confirm"
            case "N":
                system = self.shown_system()
                if system is None:
                    return "P25: no system yet"
                state = systems.get(*system)
                snap = self.snapshot
                on = not (
                    state.follow_new if state is not None else snap is None or snap.follow_new
                )
                return self._apply(
                    system,
                    lambda st: st.set_follow_new(on),
                    f"P25: newly heard talkgroups {'followed' if on else 'not followed'}",
                )
            case "delete":
                target, why = self._target()
                if target is None:
                    return why or "P25: no row here"
                self.pending = ("delete", target, now)
                return f"P25: delete {self._what(target)}? Press y to confirm"
            case "r":
                target, why = self._target()
                if target is None:
                    return why or "P25: no row here"
                if isinstance(target, (SystemTarget, SiteTarget)):
                    return SYSTEMS_HINT  # not reached: the systems view answers its keys first
                state = self._state(target.system)
                if isinstance(target, UnitTarget):
                    unit = state.unit(target.unit) if state is not None else None
                    self.prompt = (target, (unit.alias or "") if unit is not None else "")
                else:
                    row = state.get(target.group) if state is not None else None
                    self.prompt = (target, (row.alias or "") if row is not None else "")
                return None
            case "s":
                self.sort_heard = not self.sort_heard
                return (
                    "P25 talkgroups: by last heard"
                    if self.sort_heard
                    else "P25 talkgroups: by number"
                )
            case "t":
                self.whole_system = not self.whole_system
                if self.whole_system:
                    return "P25 talkgroups: the whole system's"
                nac = self.snapshot.nac if self.snapshot is not None else None
                return (
                    f"P25 talkgroups: NAC {nac:03X}'s"
                    if nac is not None
                    else "P25 talkgroups: this NAC's"
                )
            case _:
                return None
        return None

    def cancel_pending(self, now: float | None = None) -> bool:
        """The confirmation's time ran out (the keyboard's timer): whether one was pending."""
        if self.pending is None:
            return False
        self.pending = None
        return True

    def system_label(self, system: tuple[int, int]) -> str:
        return system_name(system, self._shared_sysid(system))

    @staticmethod
    def system_title(system: tuple[int, int] | None) -> str | None:
        """The system's name from a sites import (DESIGN-M4c 12.11), plain text; None without one."""
        state = systems.get(*system) if system is not None else None
        return None if state is None else state.name

    def _where(self, target: AnyTarget) -> str:
        assert target.system is not None
        if isinstance(target, SystemTarget):
            return ""
        if isinstance(target, SiteTarget):
            return f" of {escape(shown(target.system, self.system_title(target.system)))}"
        return "" if target.system == self.system else f" ({self.system_label(target.system)})"

    def _what(self, target: AnyTarget) -> str:
        """What Del's confirmation names (markup: the names escaped): a system with everything that goes with it
        (DESIGN-M4c section 8)."""
        if isinstance(target, SystemTarget):
            assert target.system is not None
            state = self._state(target.system)
            if state is not None:
                counts = counts_text(len(state.sites), len(state), state.unit_count())
                return f"{escape(target.label())}: {counts}, with their names and choices"
        return f"{escape(target.label())}{self._where(target)}"

    def _enter(self) -> str | None:
        """Enter in the systems view (section 7): on a system, its sites rows; on a site, it is chosen (the keyboard
        applies `choose` to the device: section 6)."""
        target, why = self._target()
        if target is None:
            return why or "P25: no row here"
        if isinstance(target, SystemTarget):
            self.open = target.system
            self._key, self._index = None, 0
            state = self._state(target.system)
            n = len(state.sites) if state is not None else 0
            return (
                f"P25 systems: {escape(target.label())}, {n} site{'s' if n != 1 else ''} "
                "(Enter chooses one, Esc back)"
            )
        if isinstance(target, SiteTarget):
            assert target.system is not None
            self.choose = (target.system, target.site)
        return None

    def systems_header(self) -> list[str]:
        """The systems view's header (plain text): how many systems; or the open system, its sites and the rate its
        sites' "would hold" is judged at."""
        if self.open is None:
            n = len(systems.known())
            return [f"{n} system{'s' if n != 1 else ''}"]
        state = self._state(self.open)
        name = state.name if state is not None else None
        # the name after the key, so a cropped header keeps the key (R96-2)
        out = [key_text(self.open) + (f" {name}" if name else "")]
        n = len(state.sites) if state is not None else 0
        out.append(f"{n} site{'s' if n != 1 else ''}" if state is not None else "deleted")  # R101-2
        rate = self._device(self.view_snapshot())[0]  # also before the first snapshot (R103-1)
        if rate > 0:
            out.append(f"at {rate / 1e6:g} MS/s")
        return out

    def systems_empty(self) -> str:
        """Why the systems view has no rows (plain text)."""
        if self.open is None:
            return "no systems known yet"
        if self._state(self.open) is None:
            return f"{shown(self.open, None)} was deleted (Esc: back)"
        return "no sites known (Esc: back)"

    def back(self) -> str | None:
        """Esc (section 7): in a system's sites rows, back to the systems rows, the cursor on that system's; None
        elsewhere (Esc then gives the keys back, as Tab)."""
        if VIEWS[self.view] != "systems" or self.open is None:
            return None
        key, self.open = ("system", self.open), None
        rows = self.rows()
        # on that system's row; when it has none (deleted meanwhile) on the row shown, which then is the cursor's (D4)
        self._key, self._index = (key if index_of(rows, key) is not None else None), 0
        self.cursor(rows)
        return "P25: systems"

    def hint(self) -> str | None:
        """The systems view's keys, for the keyboard's hint there; None in the other views (theirs)."""
        return SYSTEMS_HINT if VIEWS[self.view] == "systems" else None

    @staticmethod
    def _apply(
        system: tuple[int, int], op: Callable[[systems.SystemState], object], done: str
    ) -> str:
        """A user's change (DESIGN-M4b 6.3); the status line says when it won't be saved (read-only, failed). Refused
        while the database loads (DESIGN-M4c 12.15b), and to a system deleted since the key named it (a confirmation
        or an alias typed across the deletion: Table J)."""
        try:
            systems.user(system, op)
        except systems.DatabaseLoading:
            return "P25 database loading: try again when it's loaded"
        except systems.SystemDeleted:
            return f"P25: {system[0]:05X}-{system[1]:03X} was deleted (it returns when its broadcasts confirm it again)"
        store = p25store.get()
        notice = store.notice() if store is not None else None
        # the store's text escaped: it may hold a path or an OS error (R58-3)
        return done + (f" ({escape(notice)})" if notice else "")

    def _toggle(self) -> str:
        target, why, row = self._target_row()
        if target is None or row is None:
            return why or "P25: no talkgroup here"
        if isinstance(target, (SystemTarget, SiteTarget)):
            return SYSTEMS_HINT  # not reached: the systems view answers its keys first
        assert target.system is not None
        if isinstance(target, UnitTarget):
            # the units view: watch (9.2), as the row shows it
            watch = not row.followed
            unit = target.unit
            return self._apply(
                target.system,
                lambda st: st.set_watch(unit, watch),
                f"P25: {target.label()}{self._where(target)} {'watched' if watch else 'not watched'}",
            )
        # as the row shows it (the table's choice, or the default while the database loads)
        on = not row.followed
        return self._apply(
            target.system,
            lambda st: st.set_follow(target.group, on),
            f"P25: TG {target.group}{self._where(target)} {'followed' if on else 'not followed'}",
        )

    def _priority(self) -> str:
        """`p`: the row's talkgroup becomes its system's priority talkgroup, or stops being it (section 8)."""
        target, why = self._target()
        if not isinstance(target, Target):
            return why or "P25: no talkgroup here"
        assert target.system is not None
        group = None if self._is_priority(target.system, target.group) else target.group
        where = self._where(target)
        done = (
            f"P25: TG {target.group}{where} is the priority talkgroup (followed)"
            if group is not None
            else f"P25: TG {target.group}{where} is no longer the priority talkgroup"
        )
        return self._apply(target.system, lambda st: st.set_priority(group), done)

    def _rescan(self) -> str:
        target, why = self._target()
        if not isinstance(target, Target):
            return why or "P25: no talkgroup here"
        assert target.system is not None
        return self._apply(
            target.system,
            lambda st: st.rescan(target.group),
            f"P25: TG {target.group}{self._where(target)}: its next encrypted call is looked at",
        )

    def _delete(self, target: AnyTarget) -> str:
        """`y` after Del: the captured target deleted, whatever the rows or the system are by now (D3)."""
        assert target.system is not None
        if isinstance(target, SystemTarget):
            return self._delete_system(target)
        state = self._state(target.system)
        if isinstance(target, SiteTarget):
            key = target.site
            took: list[list[tuple[int, int, int]]] = []
            what = f"{escape(target.label())}{self._where(target)}"
            if (
                state is None
            ):  # its system has no table (deleted since Del): a site's deletion never makes one
                return f"P25: {what} is already gone"
            done = f"P25: {what} deleted (heard again, it returns as heard)"
            text = self._apply(target.system, lambda st: took.append(st.delete_sites([key])), done)
            if took and not took[0]:  # gone since Del (a re-import, the console)
                return f"P25: {what} is already gone"
            return text
        if isinstance(target, UnitTarget):
            unit = target.unit
            if state is not None and state.unit(unit) is None:
                return f"P25: {target.label()}{self._where(target)} is already gone"
            return self._apply(
                target.system,
                lambda st: st.delete_units([unit]),
                f"P25: {target.label()}{self._where(target)} deleted (heard again, it's a new unit)",
            )
        if state is not None and state.get(target.group) is None:
            return f"P25: TG {target.group}{self._where(target)} is already gone"
        return self._apply(
            target.system,
            lambda st: st.delete([target.group]),
            f"P25: TG {target.group}{self._where(target)} deleted (heard again, it starts afresh)",
        )

    def _delete_system(self, target: SystemTarget) -> str:
        """Del + y on a system (section 8, Table J): everything that is its, in memory at once and in the file in one
        transaction (`systems.delete_system`, which refuses it while the database loads, 12.15b)."""
        assert target.system is not None
        label = escape(target.label())
        if self._state(target.system) is None:
            return f"P25: {label} is already gone"
        try:
            counts = systems.delete_system(target.system)
        except systems.DatabaseLoading:
            return "P25 database loading: try again when it's loaded"
        if counts is None:
            return f"P25: {label} is already gone"
        if self.open == target.system:  # its sites rows were open: back to the systems rows
            self.open = None
            self._key, self._index = None, 0
        store = p25store.get()
        notice = store.notice() if store is not None else None
        done = f"P25: deleted {label}: {counts_text(*counts)}"
        return done + (f" ({escape(notice)})" if notice else "")

    def answer(self, text: str) -> str:
        """The alias prompt's Enter (7.2): the alias set on the target captured at `r` (empty: cleared)."""
        if self.prompt is None:
            return "P25: no alias asked for"
        target, _ = self.prompt
        self.prompt = None
        name = systems.one_line(text).strip()[:ALIAS_MAX]
        assert target.system is not None
        if isinstance(target, UnitTarget):
            unit = target.unit
            done = (
                f"P25: {target.label()}{self._where(target)}: alias '{escape(format_alias(name))}'"
                if name
                else f"P25: {target.label()}{self._where(target)}: alias cleared"
            )
            return self._apply(
                target.system, lambda st: st.set_unit_alias(unit, name or None), done
            )
        done = (
            f"P25: TG {target.group}{self._where(target)}: alias '{escape(name)}'"  # R58-3
            if name
            else f"P25: TG {target.group}{self._where(target)}: alias cleared"
        )
        return self._apply(target.system, lambda st: st.set_alias(target.group, name or None), done)

    def cancel_prompt(self) -> None:
        self.prompt = None

    def prompt_label(self) -> str:
        assert self.prompt is not None
        target, _ = self.prompt
        return f"Alias for {target.label()}{self._where(target)}: "

    # --- the alert ---

    def outside_alert(self, wide: bool = True) -> tuple[str, str] | None:
        """A chosen call granted outside the capture (10.1 item 10): the view's top line and its remedy, each one line
        of at most 42 cells when not `wide`."""
        snap = self.snapshot
        if snap is None or snap.capture is None:
            return None
        state = self._state(self.system)
        for c in snap.channels:
            if (
                c.inside is False
                and c.call.slot is None
                and c.call.frequency_hz is not None
                and (state is None or state.chosen(c.call.group, c.call.source))
            ):
                low, high = snap.capture
                freq = c.call.frequency_hz / 1e6
                if wide:
                    line = (
                        f"TG {c.call.group} on {freq:.4f} is outside the capture "
                        f"({low / 1e6:.1f}-{high / 1e6:.1f})"
                    )
                else:
                    line = f"TG {c.call.group} {freq:.4f} outside {low / 1e6:.1f}-{high / 1e6:.1f}"
                return line, fit_remedy(snap, wide)
        return None

    def new_alerts(self) -> list[str]:
        """For the status line, once each: a chosen call outside the capture; the user's changes not saved yet after 5 s
        (the database busy: Table D)."""
        snap = self.snapshot
        if snap is None:
            return []
        out = []
        store = p25store.get()
        busy = store.busy() if store is not None else 0
        if busy and not self._busy_said:
            out.append(
                f"P25: {busy} change{'s' if busy != 1 else ''} not saved yet (database busy)"
            )
        self._busy_said = bool(busy)  # said again only after they commit and a new delay begins
        failed = activity_log.get().notice()  # a write that failed (Table F): once
        if failed is not None:
            out.append(failed)
        state = self._state(self.system)
        for c in snap.channels:
            call = c.call
            # a TDMA call is left out: `c` and `p25 fit` place FDMA channels only (R57-5)
            tdma = call.slot is not None
            if (
                c.inside is not False
                or call.frequency_hz is None
                or tdma
                or call.cid in self._alerted
            ):
                continue
            if state is not None and not state.chosen(call.group, call.source):
                continue
            self._alerted.add(call.cid)
            remedy = fit_remedy(snap, False)
            out.append(
                f"P25: TG {call.group} on {call.frequency_hz / 1e6:.4f} is outside the capture"
                + (f" ({remedy})" if remedy else "")
            )
        return out
