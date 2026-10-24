"""The P25 systems heard and their talkgroups: which ones are followed, what has been learned of each, and their names.

One `SystemState` per system (WACN and system ID), shared by the decoder (the pipeline thread), which reads the follow
choices and records what it hears and learns, the P25 panel and console commands (the main thread), which change the
choices and names, and the store (`store.py`, its own thread), which mirrors them in the database. A lock guards each,
and its rows are immutable.

- **Follow:** a talkgroup with a row follows its override if it has one, else the system's `follow_default`; one without
  a row (never heard, or deleted) follows `follow_new`. A row created when heard takes `follow_new` (an override only
  when that differs from the default). `all`/`none` set both defaults and clear every override.
- **Encryption** is learned from the calls, not the grants: a grant says only whether a call is encrypted, while the
  algorithm and key ID travel in the call itself. Every key learned is kept (with when it was last seen); `flag_wrong`
  marks a talkgroup whose flagged call showed clear (its flagged calls are then always looked at); a rescan (`e`) asks
  for one more look at the next flagged call, until a call taken after it adds or refreshes a key.
- **The NACs** each talkgroup was heard on are kept, so the panel can show the current NAC's talkgroups; an index from
  NAC to talkgroups is kept beside them.
- **Names:** the user's alias, and RadioReference's alpha tag, description, mode, tag and category from an import.
- **The priority talkgroup** (DESIGN-M4b section 8): one per system; setting it turns its follow on; turning it off,
  `none` and Del clear it (Table C rows 3, 4, 8-10).
- **Saved** (DESIGN-M4b 6.3): every change the user makes is queued for the store with the row's value, under the lock,
  as it is made (an op); what the decoder hears and learns marks its row dirty, and a flush takes the dirty rows' values
  under the lock. Both go to the store's ordered queue, so the file follows memory, op by op.
- **The registry and the store's load** (Table D): with no store (tests, harnesses: DISABLED) a table is made when
  first needed. With one, nothing exists before its load: a system the decoder confirms meanwhile gets its table at the
  load's end, and the user's changes are held and applied then, in order.

`keys` and `nacs` are kept as their saved text until shown (R47-3): `alg,kid,ms;...` and `nac,ms;...`, times in
milliseconds of capture time, oldest first.
"""

from __future__ import annotations

import logging
import re
import threading
from bisect import bisect_left, insort
from collections.abc import Callable, Iterable
from itertools import compress, repeat
from typing import Any, NamedTuple

from tsdr.radio.decoders.p25 import voice

logger = logging.getLogger(__name__)

_CLEAR = voice.ALGID_CLEAR


def ms(t: float) -> int:
    return round(t * 1000)


# control characters, line and paragraph separators, and the bidi embeddings, overrides and isolates (which reorder
# the rest of a row in a terminal that applies them: R62-2)
_CONTROLS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]")


def one_line(text: str) -> str:
    """A name with its control characters (a newline, a tab, a C1 code, a bidi override) as spaces, so its row stays one
    line, in order (R58-6, R62-2)."""
    return _CONTROLS.sub(" ", text)


def _has_key(keys: str) -> bool:
    """A key other than clear among `keys` (their text)."""
    return any(int(part[: part.index(",")]) != _CLEAR for part in keys.split(";") if part)


class Talkgroup(NamedTuple):
    group: int
    follow: bool | None = None  # the user's override; None: the system's default
    alias: str | None = None  # the user's name for it
    name: str | None = None  # RadioReference's alpha tag (an import)
    description: str | None = None
    mode: str | None = None  # RadioReference's mode: D, DE, De, T, TE, Te...
    tag: str | None = None
    category: str | None = None
    first_heard: float = 0.0  # capture time; 0: never heard (imported, or named by the user only)
    last_heard: float = 0.0
    calls: int = 0  # new calls heard
    seen_flagged: bool = False  # a grant flagged encrypted
    seen_clear_flag: bool = False  # a grant not flagged
    seen_clear_voice: bool = False  # a followed call's own algorithm showed clear
    flag_wrong: bool = False  # a flagged call's own algorithm showed clear
    # every (algorithm, key ID) learned, with when last seen: "alg,kid,ms;..." oldest first
    keys: str = ""
    nacs: str = ""  # the NACs it was heard on, with when: "nac,ms;..."
    has_key: bool = False  # derived from `keys`: a key other than clear learned

    @property
    def encrypted_key(self) -> bool:
        """A key other than clear learned."""
        return self.has_key

    def key_list(self) -> tuple[tuple[int, int, float], ...]:
        """(algorithm, key ID, last seen), oldest first."""
        out = []
        for part in self.keys.split(";"):
            if part:
                a, k, t = part.split(",")
                out.append((int(a), int(k), int(t) / 1000))
        return tuple(out)

    def nac_list(self) -> tuple[tuple[int, float], ...]:
        """(NAC, last heard)."""
        out = []
        for part in self.nacs.split(";"):
            if part:
                n, t = part.split(",")
                out.append((int(n), int(t) / 1000))
        return tuple(out)

    @property
    def latest_key(self) -> tuple[int, int] | None:
        """The latest non-clear key."""
        keys = [k for k in self.key_list() if k[0] != _CLEAR]
        if not keys:
            return None
        alg, kid, _ = max(keys, key=lambda k: k[2])
        return alg, kid

    @property
    def shown_name(self) -> str | None:
        """The alias, else the imported name (DESIGN-M4b 3.3)."""
        return self.alias or self.name


# The fields an import sets (the rest stays as it is: 7.1)
IMPORTED = ("name", "description", "mode", "tag", "category")


class Site(NamedTuple):
    """A site: one row per key (system ID, RFSS, site) with two sources (DESIGN-M4c section 3). Heard: its control
    channel named it, as its own (RFSS_STS_BCST) or an adjacent one (ADJ_STS_BCST, with the system ID it announced);
    `first_heard` 0 when never heard. Imported: a sites CSV gave the rest (section 4); `control` empty when never
    imported. An import never writes a heard field; hearing never writes an imported field (S1)."""

    sysid: int
    rfss: int
    site: int
    cc_hz: int | None
    adjacent: bool
    first_heard: float
    last_heard: float
    name: str | None = None
    county: str | None = None
    nac: int | None = None  # None: blank in the CSV (unknown), or never imported
    control: tuple[int, ...] = ()  # the control channels in Hz, in the page's order
    voice: tuple[int, ...] = ()

    @property
    def heard(self) -> bool:
        return self.first_heard != 0

    @property
    def imported(self) -> bool:
        return bool(self.control)

    def control_channel(self, now: float) -> int | None:
        """The channel choosing the site tunes to (DESIGN-M4c section 6, 12.13a): the control channel heard within
        `RECENT_S`, else the first imported, else the one heard however long ago; None when neither is known."""
        heard = self.cc_hz if self.heard else None
        if heard is not None and now - self.last_heard <= RECENT_S:
            return heard
        if self.control:
            return self.control[0]
        return heard

    def plan(
        self, now: float, decoded: tuple[int, frozenset[int], frozenset[int]] | None = None
    ) -> tuple[int, frozenset[int], frozenset[int]] | None:
        """What choosing the site places (section 6): (the dial, the channels to hold, those only kept off the LO);
        `decoded` the decoder's own (`site_channels()`) when it decodes this site, whose channels heard count too.
        None without a control channel known."""
        dial = self.control_channel(now)
        if dial is None:
            return None
        channels = {*self.control, *self.voice, *([self.cc_hz] if self.cc_hz is not None else [])}
        avoid: frozenset[int] = frozenset()
        if decoded is not None:
            channels |= decoded[1]
            avoid = decoded[2]
        return dial, frozenset(channels), avoid


class _SiteView(NamedTuple):
    version: int  # `SystemState._sites_version` when it was taken
    sites: tuple[Site, ...]  # by key
    keys: tuple[tuple[int, int, int], ...]
    heard: int
    imported: int


# A control channel heard within this long is the site's (the owner, 2026-10-22: "recently" = within 24 hours)
RECENT_S = 24 * 3600.0

# A site's imported fields, as a sites CSV gives them (`sites_import.py`): (name, county, NAC, control Hz, voice Hz)
SITE_IMPORTED = ("name", "county", "nac", "control", "voice")
SiteImported = tuple[str | None, str | None, int | None, tuple[int, ...], tuple[int, ...]]


def _imported(site: Site, values: SiteImported) -> Site:
    name, county, nac, control, voice = values
    return site._replace(name=name, county=county, nac=nac, control=control, voice=voice)


# Unit IDs that aren't units (DESIGN-M4b 3.4): none (0), and the top of the 24-bit range, kept for the infrastructure's
# own addresses. The set is TIA-102.AABC's as recalled (the document wasn't at hand: M4b3-NOTES.md); OP25 rejects 0 and
# 0xFFFFFF. Recording none of them is the safe side: a real unit there would only go unrecorded.
NOT_UNITS_FROM = 0xFFFFFC


def _remove(ids: list[int], x: int) -> None:
    """`x` out of the sorted list `ids`, if there."""
    i = bisect_left(ids, x)
    if i < len(ids) and ids[i] == x:
        del ids[i]


def is_unit(unit: int | None) -> bool:
    return unit is not None and 0 < unit < NOT_UNITS_FROM


class Unit(NamedTuple):
    """A unit (a radio) of a system (3.4; the `units` table): what the control channel and the followed calls said of
    it, and the user's alias and watch."""

    unit: int
    first_seen: float | None = None  # capture time; None: never heard (watched or named first)
    last_seen: float | None = None
    transmissions: int = 0  # times heard talking: once per (call, unit)
    last_group: int | None = None  # the last talkgroup it talked on
    last_aff_group: int | None = None  # the last talkgroup it affiliated to (accepted)
    last_rfss: int | None = None  # its last site (an accepted affiliation or registration)
    last_site: int | None = None
    alias: str | None = None
    watch: bool = False


_WATCH = Unit._fields.index("watch")


class Write(NamedTuple):
    """One write for the store's queue, its values taken under the system's lock (6.3):
    - "tg": whole-row upserts of `rows` (Talkgroups);
    - "tg_delete": the talkgroups `rows` (their numbers) deleted;
    - "system": the system's row (`rows`: one `SystemRow`);
    - "all": the system's row, and every talkgroup's override cleared (`all`/`none`: one UPDATE);
    - "sites": upserts of `rows` (Sites);
    - "site_import": a sites import (DESIGN-M4c sections 3-4), one transaction: `rows` is (the system's `SystemRow`,
      the sites written, the keys of the sites deleted) (R91-1); "site_delete": the sites `rows` (their keys) deleted;
    - "system_delete": everything of the system deleted, children first, in one transaction (DESIGN-M4c section 8);
    - "units": upserts of `rows` (Units); "unit_delete": the units `rows` (their IDs) deleted."""

    kind: str
    key: tuple[int, int]
    rows: tuple
    user: bool  # a user's change (counted until committed: R44-5)


class SystemRow(NamedTuple):
    follow_default: bool
    follow_new: bool
    first_heard: float
    last_heard: float
    nacs: str  # the NACs its control channels used: "nac,ms;..."
    priority: int | None = None  # the priority talkgroup (section 8)
    name: str | None = None  # from a sites import (DESIGN-M4c section 3)


def _nac_text(nacs: dict[int, float]) -> str:
    return ";".join(f"{n},{ms(t)}" for n, t in nacs.items())


class SystemState:
    def __init__(self, wacn: int, sysid: int) -> None:
        self.key = (wacn, sysid)
        self._lock = threading.Lock()
        self._rows: dict[int, Talkgroup] = {}
        self.follow_default = True
        self.follow_new = True
        self.priority: int | None = None
        self.first_heard = 0.0
        self.last_heard = 0.0
        # rescans waiting for a look: group -> the rescan's serial (a call taken under it clears that one only)
        self._pending: dict[int, int] = {}
        self._rescans = 0
        self.nacs: dict[int, float] = {}  # the NACs its control channels used: NAC -> last heard
        self.sites: dict[tuple[int, int, int], Site] = {}  # (system ID, RFSS, site) -> its row
        # bumped by every change to `sites`, under the lock: the systems view's reads are kept by it (`_site_view`)
        self._sites_version = 0
        self._site_view: _SiteView | None = None
        self.name: str | None = None  # from a sites import (DESIGN-M4c section 3)
        self._site_nacs: frozenset[int] = frozenset()  # the imported sites' NACs (S4)
        self._by_nac: dict[int, set[int]] = {}  # NAC -> the talkgroups heard on it
        # what the decoder changed since the last flush
        self._dirty: set[int] = set()
        self._dirty_sites: set[tuple[int, int, int]] = set()
        self._units: dict[int, Unit] = {}
        # the unit IDs in the units view's order (9.1): those heard this session, then the others; each by ID
        self._session_units: list[int] = []
        self._other_units: list[int] = []
        self._heard_now: set[int] = set()
        self._watched: set[int] = set()
        self._dirty_units: set[int] = set()
        self._dirty_system = False
        # counts the changes that can change a name (the panel's name column is cached by it)
        self._names = 0
        self._name_width: tuple[int, int] | None = None
        # its row is in the file, or queued for it ahead of anything queued now (I29, R58-1)
        self.in_file = False
        # deleted (DESIGN-M4c section 8): a reference kept elsewhere writes nothing more (S3, I29)
        self.deleted = False

    # --- reads (any thread: one dict lookup of an immutable row) ---

    def get(self, group: int) -> Talkgroup | None:
        return self._rows.get(group)

    def follows(self, group: int) -> bool:
        row = self._rows.get(group)
        if row is None:
            return self.follow_new
        return self.follow_default if row.follow is None else row.follow

    def chosen(self, group: int, talker: int | None) -> bool:
        """A call is followed when its talkgroup is, or its talker (its own grants', its own voice's: C2) is a watched
        unit (4.3: `chosen`)."""
        return self.follows(group) or (talker is not None and talker in self._watched)

    def pending(self, group: int) -> bool:
        return group in self._pending

    def look(self, group: int) -> int | None:
        """The rescan a call taken now looks for, if one is pending."""
        return self._pending.get(group)

    def skips_flagged(self, group: int) -> bool:
        """A flagged grant of this talkgroup isn't taken: a key other than clear known, the flag not known wrong, and no
        look pending."""
        row = self._rows.get(group)
        return row is not None and row.has_key and not row.flag_wrong and group not in self._pending

    def rows(self) -> list[Talkgroup]:
        with self._lock:
            return [self._rows[g] for g in sorted(self._rows)]

    def groups(self) -> list[int]:
        """Every talkgroup with a row, by number."""
        with self._lock:
            return sorted(self._rows)

    def name_width(self, cell_len: Callable[[str], int], cap: int) -> int:
        """The widest shown name among the rows (at most `cap` cells): the panel's name column. Recomputed only after a
        name could have changed (the user's changes, an import, a Del, the load), not as calls are heard; from a
        snapshot of the rows, outside the lock (R58-5)."""
        with self._lock:
            names = self._names
            if self._name_width is not None and self._name_width[0] == names:
                return self._name_width[1]
            rows = list(self._rows.values())
        widest = 0
        for r in rows:
            name = r.alias or r.name
            if name:
                widest = max(widest, len(name) if name.isascii() else cell_len(name))
                if widest >= cap:
                    break
        self._name_width = (names, min(widest, cap))
        return self._name_width[1]

    def groups_on(self, nac: int) -> list[int]:
        """The talkgroups heard on `nac`, by number (the kept index)."""
        with self._lock:
            return sorted(self._by_nac.get(nac, ()))

    def __len__(self) -> int:
        return len(self._rows)

    # --- units (3.4, 9.1; any thread: immutable rows) ---

    def unit(self, unit: int) -> Unit | None:
        return self._units.get(unit)

    def units(self) -> list[Unit]:
        """Every unit's row, by unit ID."""
        with self._lock:
            return [self._units[u] for u in sorted(self._units)]

    def unit_count(self) -> int:
        return len(self._units)

    def unit_order(self) -> tuple[list[int], list[int]]:
        """The units view's IDs: those heard this session, and the others (copies, each by ID)."""
        with self._lock:
            return self._session_units[:], self._other_units[:]

    def watched(self) -> frozenset[int]:
        return frozenset(self._watched)

    def is_watched(self, unit: int | None) -> bool:
        return unit is not None and unit in self._watched

    def system_row(self) -> SystemRow:
        return SystemRow(
            self.follow_default,
            self.follow_new,
            self.first_heard,
            self.last_heard,
            _nac_text(self.nacs),
            self.priority,
            self.name,
        )

    def site_list(self) -> tuple[Site, ...]:
        """Its sites by key (system ID, RFSS, site), taken under its lock for readers off the pipeline thread (which
        adds a site heard meanwhile); kept until the sites change (the systems view reads it at every refresh)."""
        return self.site_view().sites

    def site_view(self) -> _SiteView:
        """Its sites as the systems view reads them (by key, their keys, how many heard and imported), made again only
        after the sites changed (`version`)."""
        with self._lock:
            view = self._site_view
            if view is not None and view.version == self._sites_version:
                return view
            keys = tuple(sorted(self.sites))
            sites = tuple(self.sites[k] for k in keys)
            version = self._sites_version
        view = _SiteView(
            version, sites, keys, sum(x.heard for x in sites), sum(x.imported for x in sites)
        )
        self._site_view = view
        return view

    def site_nacs(self) -> list[int]:
        """The NACs its control channels used, heard or an imported site's (S4), ascending."""
        with self._lock:
            return sorted(self.nacs.keys() | self._site_nacs)

    def uses_nac(self, nac: int) -> bool:
        """Whether its control channels used `nac`: heard on them, or an imported site's (M4b 3.1b with DESIGN-M4c
        S4)."""
        return nac in self.nacs or nac in self._site_nacs

    # --- the decoder's (pipeline thread) ---

    def heard(
        self, group: int, now: float, new_call: bool, flagged: bool | None, nac: int | None
    ) -> None:
        """A grant (`flagged` its encrypted flag) or update (None) for `group`; `new_call` when it starts a call."""
        with self._lock:
            row = self._row(group, now)
            nacs = row.nacs
            if nac is not None:
                kept = [p for p in nacs.split(";") if p and int(p[: p.index(",")]) != nac]
                nacs = ";".join([*kept, f"{nac},{ms(now)}"])
                index = self._by_nac.setdefault(nac, set())
                index.add(group)
            self._rows[group] = row._replace(
                first_heard=row.first_heard or now,
                last_heard=max(row.last_heard, now),
                calls=row.calls + new_call,
                seen_flagged=row.seen_flagged or flagged is True,
                seen_clear_flag=row.seen_clear_flag or flagged is False,
                nacs=nacs,
            )
            self._dirty.add(group)

    def learn(
        self, group: int, algid: int, kid: int, now: float, call_flagged: bool, look: int | None
    ) -> None:
        """A followed call's own algorithm and key: a non-clear one, or clear on a flagged call (which marks the flag
        wrong). `look`: the rescan pending when the call was taken, which this clears (not a later one)."""
        with self._lock:
            row = self._row(group, now)
            kept = [
                p for p in row.keys.split(";") if p and p.split(",")[:2] != [str(algid), str(kid)]
            ]
            keys = ";".join([*kept, f"{algid},{kid},{ms(now)}"])
            clear = algid == _CLEAR
            self._rows[group] = row._replace(
                keys=keys,
                has_key=row.has_key or not clear,
                flag_wrong=row.flag_wrong or (clear and call_flagged),
                # R52-5: a followed call's own clear algorithm, flagged or not (3.3)
                seen_clear_voice=row.seen_clear_voice or clear,
            )
            self._dirty.add(group)
            if look is not None and self._pending.get(group) == look:
                del self._pending[group]

    def clear_voice(self, group: int, now: float) -> None:
        """A followed, unflagged call's own algorithm showed clear."""
        with self._lock:
            row = self._row(group, now)
            if not row.seen_clear_voice:
                self._rows[group] = row._replace(seen_clear_voice=True)
                self._dirty.add(group)

    def heard_nac(self, nac: int, now: float) -> None:
        with self._lock:
            self.nacs[nac] = max(self.nacs.get(nac, now), now)
            self.last_heard = max(self.last_heard, now)
            self._dirty_system = True

    def heard_system(self, now: float) -> None:
        """Its broadcasts heard (the decoder confirmed it: R49-4)."""
        with self._lock:
            self.first_heard = self.first_heard or now
            self.last_heard = max(self.last_heard, now)
            self._dirty_system = True

    def unit_heard(
        self,
        unit: int | None,
        now: float,
        *,
        group: int | None = None,
        transmission: bool = False,
        aff_group: int | None = None,
        site: tuple[int, int] | None = None,
    ) -> None:
        """A unit named by one of 9.1's messages (Table G row 1): heard now; `group` its talkgroup when it talks (a
        group grant, its call's voice), `transmission` once per (call, unit), `aff_group` an accepted affiliation's
        talkgroup, `site` (RFSS, site) an accepted affiliation's or registration's. Never 0 nor the infrastructure's
        addresses."""
        if not is_unit(unit):
            return
        assert unit is not None
        with self._lock:
            row = self._units.get(unit)
            if unit not in self._heard_now:
                self._heard_now.add(unit)
                insort(self._session_units, unit)
                if row is not None:
                    _remove(self._other_units, unit)
            if row is None:
                row = Unit(unit)
            rfss, site_n = site if site is not None else (row.last_rfss, row.last_site)
            self._units[unit] = row._replace(
                first_seen=row.first_seen if row.first_seen is not None else now,
                last_seen=now if row.last_seen is None else max(row.last_seen, now),
                transmissions=row.transmissions + 1 if transmission else row.transmissions,
                last_group=group if group is not None else row.last_group,
                last_aff_group=aff_group if aff_group is not None else row.last_aff_group,
                last_rfss=rfss,
                last_site=site_n,
            )
            self._dirty_units.add(unit)

    def heard_site(
        self, sysid: int, rfss: int, site: int, cc_hz: int | None, adjacent: bool, now: float
    ) -> None:
        """A site its control channel names: its own, or an adjacent one. Saved when it is new (or known only from an
        import: its heard fields set, the imported ones kept: Table H rows 1-2), or its channel or kind changed, or
        every minute it stays heard (the last heard time)."""
        key = (sysid, rfss, site)
        with self._lock:
            old = self.sites.get(key)
            if old is None:
                new = Site(sysid, rfss, site, cc_hz, adjacent, now, now)
            elif not old.heard:
                new = old._replace(cc_hz=cc_hz, adjacent=adjacent, first_heard=now, last_heard=now)
            else:
                new = old._replace(
                    cc_hz=cc_hz if cc_hz is not None else old.cc_hz,
                    adjacent=old.adjacent and adjacent,  # heard as its own once: its own
                    last_heard=max(old.last_heard, now),
                )
                if new[:5] == old[:5] and new.last_heard - old.last_heard < 60.0:
                    return  # nothing new to save yet
            self.sites[key] = new
            self._sites_version += 1
            self._dirty_sites.add(key)

    def _row(self, group: int, now: float) -> Talkgroup:
        """The row, created as Table C row 1 says (`follow_new`, stored as an override only when it differs from the
        default)."""
        row = self._rows.get(group)
        if row is None:
            follow = None if self.follow_new == self.follow_default else self.follow_new
            row = Talkgroup(group, follow, first_heard=now)
        return row

    # --- the flush (the store's thread) ---

    def flush(self) -> None:
        """The rows the decoder changed since the last flush queued with their values now, and the dirty sets cleared,
        under the lock (6.3: a value taken and queued at once, so no op queued between can be overwritten by an older
        value)."""
        with self._lock:
            if self.deleted:
                return
            if self._dirty_system:
                self._op(Write("system", self.key, (self.system_row(),), False))
            if self._dirty_sites:
                self._op(
                    Write("sites", self.key, tuple(self.sites[k] for k in self._dirty_sites), False)
                )
            units = tuple(self._units[u] for u in self._dirty_units if u in self._units)
            if units:
                self._op(Write("units", self.key, units, False))
            self._dirty_units = set()
            rows = tuple(self._rows[g] for g in self._dirty if g in self._rows)
            if rows:
                self._op(Write("tg", self.key, rows, False))
            self._dirty_system = False
            self._dirty_sites = set()
            self._dirty = set()

    def dirty(self) -> bool:
        return bool(self._dirty or self._dirty_sites or self._dirty_system or self._dirty_units)

    # --- the user's (main thread): each change made in memory and queued with the row's value (6.3) ---

    def _op(self, write: Write) -> None:
        """Under the lock: a write to the sink. A child row (a talkgroup, a site) is never queued before its system's
        row is in the file or queued ahead of it (I29): the store commits its queue in order, so the file never holds a
        child without its system, which the load would skip (R58-1: a kill before a new system's first flush lost the
        user's committed changes)."""
        sink = _sink
        if sink is None or self.deleted:
            return
        if write.kind in ("tg", "sites", "units") and not self.in_file:
            self._dirty_system = False
            self.in_file = sink(Write("system", self.key, (self.system_row(),), False))
        queued = sink(write)
        if write.kind in ("system", "all", "site_import") and queued:
            self.in_file = True

    def _put_rows(self, rows: Iterable[Talkgroup]) -> None:
        """Under the lock: the rows into memory, queued as one op."""
        rows = tuple(rows)
        self._names += 1
        for r in rows:
            self._rows[r.group] = r
            self._dirty.discard(r.group)  # the op carries its value now
        if rows:
            self._op(Write("tg", self.key, rows, True))

    def set_follow(self, group: int, on: bool) -> None:
        with self._lock:
            if not on and self.priority == group:
                # off on the priority talkgroup clears it (Table C row 3), queued first: the file never holds an
                # unfollowed priority (a kill between the two writes)
                self._set_priority(None)
            row = self._rows.get(group) or Talkgroup(group)
            self._put_rows([row._replace(follow=on)])

    def set_all(self, on: bool) -> None:
        """Follow every talkgroup, or none, newly heard ones the same way: the defaults swapped and every override
        cleared, one write (R46-4). Only the rows with an override are rebuilt, in place (R58-5)."""
        new = tuple.__new__
        with self._lock:
            self.follow_default = self.follow_new = on
            if not on:
                self.priority = (
                    None  # `none` clears the priority (Table C row 4); the write below carries it
                )
            rows = self._rows
            for g, r in rows.items():
                if r[1] is not None:  # `follow`
                    rows[g] = new(Talkgroup, (r[0], None, *r[2:]))
            self._dirty_system = False
            self._op(Write("all", self.key, (self.system_row(),), True))

    def set_follow_new(self, on: bool) -> None:
        with self._lock:
            self.follow_new = on
            self._dirty_system = False
            self._op(Write("system", self.key, (self.system_row(),), True))

    def set_priority(self, group: int | None) -> None:
        """The system's priority talkgroup, or none (Table C rows 8-9): the previous one is cleared; the new one's
        follow is turned on, its row made if it has none."""
        with self._lock:
            if group is not None:
                # always a row of its own, followed, and in the file ahead of the priority: written now even when memory
                # has it (one only heard isn't in the file until a flush), so `follow_new` never decides it (Table C row
                # 5), not even after a kill between the two writes
                row = self._rows.get(group) or Talkgroup(
                    group, None if self.follow_default else True
                )
                if not self.follows(group):
                    row = row._replace(follow=True)
                self._put_rows([row])
            self._set_priority(group)

    def _set_priority(self, group: int | None) -> None:
        """Under the lock: the priority set and the system's row queued with it."""
        self.priority = group
        self._dirty_system = False
        self._op(Write("system", self.key, (self.system_row(),), True))

    def _put_units(self, rows: Iterable[Unit]) -> None:
        """Under the lock: the units' rows into memory, queued as one op."""
        rows = tuple(rows)
        for r in rows:
            if r.unit not in self._units:
                insort(self._other_units, r.unit)  # named before it was heard
            self._units[r.unit] = r
            if r.watch:
                self._watched.add(r.unit)
            else:
                self._watched.discard(r.unit)
            self._dirty_units.discard(r.unit)  # the op carries its value now
        if rows:
            self._op(Write("units", self.key, rows, True))

    def set_watch(self, unit: int, on: bool) -> None:
        """Watch a unit (9.2): its group calls are followed as if their talkgroup were (Table G rows 3-4; a unit never
        heard gets a row)."""
        if not is_unit(unit):
            return
        with self._lock:
            row = self._units.get(unit) or Unit(unit)
            self._put_units([row._replace(watch=on)])

    def set_unit_alias(self, unit: int, alias: str | None) -> None:
        if not is_unit(unit):
            return
        with self._lock:
            row = self._units.get(unit) or Unit(unit)
            self._put_units([row._replace(alias=alias or None)])

    def delete_units(self, units: Iterable[int]) -> list[int]:
        """Del (Table G row 5): the units' rows removed, a watched one's too; heard again, a new unit. Those that had a
        row."""
        with self._lock:
            gone = []
            for u in units:
                if self._units.pop(u, None) is None:
                    continue
                gone.append(u)
                if u in self._heard_now:
                    self._heard_now.discard(u)
                    _remove(self._session_units, u)
                else:
                    _remove(self._other_units, u)
                self._watched.discard(u)
                self._dirty_units.discard(u)
            if gone:
                self._op(Write("unit_delete", self.key, tuple(gone), True))
            return gone

    def rescan(self, group: int, forget: bool = False) -> None:
        """Look again at the talkgroup's next flagged call; `forget` instead resets what was learned (its keys and
        `flag_wrong`). A rescan writes nothing; `forget` is an op (R46-13, R47-10)."""
        with self._lock:
            if forget:
                row = self._rows.get(group)
                if row is not None:
                    self._put_rows([row._replace(keys="", has_key=False, flag_wrong=False)])
                return
            self._rescans += 1
            self._pending[group] = self._rescans

    def set_alias(self, group: int, alias: str | None) -> None:
        """The user's name for the talkgroup (None or empty: none). A talkgroup without a row gets one, following
        `follow_new` (Table C row 7)."""
        with self._lock:
            row = self._rows.get(group)
            if row is None:
                follow = None if self.follow_new == self.follow_default else self.follow_new
                row = Talkgroup(group, follow)
            self._put_rows([row._replace(alias=alias or None)])

    def delete(self, groups: Iterable[int]) -> list[int]:
        """Del (Table C row 10): the rows removed, their keys and NACs with them; a later hearing makes a new row with
        the defaults. A pending look stays (it isn't in the row: R46-13). The talkgroups that had a row."""
        groups = list(groups)
        with self._lock:
            if self.priority in groups:
                self._set_priority(
                    None
                )  # Table C row 10, queued before the delete (as in `set_follow`)
            gone = []
            self._names += 1
            for g in groups:
                row = self._rows.pop(g, None)
                if row is None:
                    continue
                gone.append(g)
                self._dirty.discard(g)
                for n, _ in row.nac_list():
                    index = self._by_nac.get(n)
                    if index is not None:
                        index.discard(g)
            if gone:
                self._op(Write("tg_delete", self.key, tuple(gone), True))
            return gone

    def import_rows(
        self, rows: list[dict[str, str | None]], fields: tuple[str, ...], follow: bool | None
    ) -> tuple[int, int]:
        """One chunk of an import (7.1; at most 1,000 rows: R48-7), built under the lock from the rows as they are:
        `fields` of each are replaced, nothing else; new rows follow `follow` (None: `follow_new`). One op. (new,
        updated)."""
        with self._lock:
            out, new = [], 0
            for r in rows:
                group = int(r["group"])  # type: ignore[arg-type]
                row = self._rows.get(group)
                if row is None:
                    new += 1
                    on = self.follow_new if follow is None else follow
                    row = Talkgroup(group, None if on == self.follow_default else on)
                imported: dict[str, Any] = {f: r.get(f) for f in fields}
                out.append(row._replace(**imported))
            self._put_rows(out)
            return new, len(out) - new

    def import_sites(
        self, sites: dict[tuple[int, int, int], SiteImported], name: str | None
    ) -> tuple[int, int, int]:
        """A sites import of this system (DESIGN-M4c sections 3-4, S1, S2; Table H rows 3-4): `sites` maps each site's
        key to its imported fields (SITE_IMPORTED's order). Every imported field of the system's sites is replaced: a
        site in the import gets the new values (a new row when it has none); one it lacks loses its imported fields,
        and its row when nothing heard remains. The heard fields are never written; the system's name is replaced.
        One op, queued under the lock, written in one transaction. (new, updated, removed)."""
        with self._lock:
            puts, gone = [], []
            removed = 0
            for key, old in list(self.sites.items()):
                if key in sites or not old.imported:
                    continue
                removed += 1
                if old.heard:
                    self.sites[key] = _imported(old, (None, None, None, (), ()))
                    puts.append(self.sites[key])
                else:
                    del self.sites[key]
                    self._dirty_sites.discard(key)
                    gone.append(key)
            new = 0
            for key, values in sites.items():
                row = self.sites.get(key)
                if row is None:
                    new += 1
                    row = Site(*key, None, False, 0.0, 0.0)
                self.sites[key] = _imported(row, values)
                puts.append(self.sites[key])
            self.name = name
            self._sites_version += 1
            self._index_site_nacs()
            # one write, so one transaction: a kill can't leave part of it in the file (the plan's envelope; R91-1)
            self._op(
                Write("site_import", self.key, (self.system_row(), tuple(puts), tuple(gone)), True)
            )
            return new, len(sites) - new, removed

    def delete_sites(self, keys: Iterable[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        """Del of sites (DESIGN-M4c section 8, Table H row 5): their rows removed, heard and imported; heard again a
        site returns as heard, re-imported as imported. One op. The keys that had a row."""
        with self._lock:
            gone = []
            for key in keys:
                if self.sites.pop(key, None) is not None:
                    self._dirty_sites.discard(key)
                    gone.append(key)
            if gone:
                self._sites_version += 1
                self._index_site_nacs()
                self._op(Write("site_delete", self.key, tuple(gone), True))
            return gone

    def _index_site_nacs(self) -> None:
        self._site_nacs = frozenset(s.nac for s in self.sites.values() if s.nac is not None)

    # --- the load (the store's thread, before the table is published) ---

    def loaded_sites(self, sites: Iterable[Site]) -> None:
        for s in sites:
            self.sites[(s.sysid, s.rfss, s.site)] = s
        self._sites_version += 1
        self._index_site_nacs()

    def loaded_units(self, fields: list[list]) -> None:
        """A page of the load's units of this system, in unit order: an array for each of `Unit`'s fields."""
        made = list(map(tuple.__new__, repeat(Unit), zip(*fields, strict=True)))
        self._units.update(zip(fields[0], made, strict=True))
        self._other_units.extend(fields[0])  # the load reads them by unit ID: in order
        self._watched.update(compress(fields[0], fields[_WATCH]))

    def loaded(self, row: Talkgroup) -> None:
        self._rows[row.group] = row
        self._names += 1
        for part in row.nacs.split(";"):
            if part:
                n = int(part[: part.index(",")])
                index = self._by_nac.get(n)
                if index is None:
                    self._by_nac[n] = {row.group}
                else:
                    index.add(row.group)


# --- the registry ---

_systems: dict[tuple[int, int], SystemState] = {}
_registry_lock = threading.RLock()
# False while the store loads (Table D): no table exists, the user's changes are refused (DESIGN-M4c 12.15b: the devices
# running P25 are paused meanwhile), and a system the decoder confirms anyway gets its table at the load's end
_ready = True
_confirmed: dict[tuple[int, int], float] = {}
# Where ops and flushes go: the store's queue (READY), a counter of what isn't saved (READ_ONLY, FAILED), or nowhere
# (no store: DISABLED). It returns whether the write was queued for the file.
_sink: Callable[[Write], bool] | None = None


def get(wacn: int, sysid: int) -> SystemState | None:
    """The system's table, if it has one (never made here)."""
    return _systems.get((wacn, sysid))


def _make(key: tuple[int, int]) -> SystemState:
    state = _systems.get(key)
    if state is None:
        state = _systems[key] = SystemState(*key)
        state._dirty_system = True  # its row saved with the next flush
    return state


def system_for(wacn: int, sysid: int) -> SystemState:
    """The system's table, made if it has none (tests, harnesses, the store's own use); the decoder and the user's
    changes go through `confirm` and `user`, which honor the store's load."""
    with _registry_lock:
        return _make((wacn, sysid))


def ready() -> bool:
    return _ready


def confirm(key: tuple[int, int], now: float) -> SystemState | None:
    """The decoder confirmed the system (D6): its table, made if new, its heard times set (R49-4); None while the store
    loads (the table comes at the load's end: R48-5)."""
    with _registry_lock:
        if not _ready:
            _confirmed[key] = now
            return None
        state = _make(key)
    state.heard_system(now)
    return state


class SystemDeleted(LookupError):
    """A change aimed at a system deleted and not made again since (DESIGN-M4c Table J, S3)."""


class DatabaseLoading(RuntimeError):
    """A change while the P25 database loads: refused, never held (DESIGN-M4c 12.15b)."""


def user(
    key: tuple[int, int], op: Callable[[SystemState], object], *, makes: bool = False
) -> object:
    """A user's change to the system `key` (its table made if new; its row written first when the file hasn't it:
    `SystemState._op`): what `op` returned. Refused while the store loads (DatabaseLoading: nothing is held, 12.15b).
    After the system's deletion only its D6 confirmation or an import naming it (`makes`) makes it again: an ordinary
    change raises SystemDeleted (R97-1: checked here, where every change is applied, not only by its caller)."""
    with _registry_lock:
        if not _ready:
            raise DatabaseLoading()
        if not makes and _gone(key):
            raise SystemDeleted(key)
        return op(_make(key))


# Deleted systems (DESIGN-M4c section 8): each key with its deletion's serial, so every decoder on one closes its calls
# and confirms it again by D6 (Table J), which makes a new table with the defaults
_deleted: dict[tuple[int, int], int] = {}
_deletion_serial = 0


def deletion_serial() -> int:
    return _deletion_serial


def deleted(key: tuple[int, int]) -> bool:
    """Deleted and not made again (by its next D6 confirmation, or an import naming it): a user's change aimed at the
    system heard takes it for none until then (Table J), so it can't make the table again first (a paused device's
    decoder sees no chunk to reset at)."""
    return _gone(key)


def _gone(key: tuple[int, int]) -> bool:
    return key in _deleted and key not in _systems


def deleted_after(serial: int) -> tuple[set[tuple[int, int]], int]:
    """(the systems deleted since `serial`, the serial now), read together."""
    with _registry_lock:
        return {key for key, n in _deleted.items() if n > serial}, _deletion_serial


def delete_system(key: tuple[int, int]) -> tuple[int, int, int] | None:
    """Del of a system (DESIGN-M4c section 8, Table J, S3): everything that is the system's removed from memory at once
    (its sites, talkgroups and units with their names and choices, its priority, NACs and row) and from the file in one
    transaction, children first (I29). The sites, talkgroups and units it had; None for a system with no table. Refused
    while the store loads (DatabaseLoading, 12.15b)."""
    with _registry_lock:
        if not _ready:
            raise DatabaseLoading()
        return _remove_system(key)


def _remove_system(key: tuple[int, int]) -> tuple[int, int, int] | None:
    """Under the registry's lock: the table removed and its deletion queued."""
    global _deletion_serial
    state = _systems.pop(key, None)
    counts = None
    if state is not None:
        with state._lock:
            state.deleted = True  # nothing of it is written after the deletion (S3)
            counts = (len(state.sites), len(state._rows), len(state._units))
    sink = _sink
    if sink is not None:
        sink(Write("system_delete", key, (), True))
    _deletion_serial += 1
    _deleted[key] = _deletion_serial
    return counts


def known() -> list[SystemState]:
    with _registry_lock:
        return list(_systems.values())


def loading() -> None:
    """The store started its load: nothing exists until it is done."""
    global _ready
    with _registry_lock:
        _ready = False


def loaded(
    tables: dict[tuple[int, int], SystemState], sink: Callable[[Write], bool] | None
) -> None:
    """The load's end (Table D "load done"): the tables published, and a table made for each system a decoder confirmed
    meanwhile (a device run during the load anyway: D6); nothing else is replayed, since no change was held (12.15b)."""
    global _ready, _sink
    with _registry_lock:
        _systems.update(tables)
        _sink = sink
        try:
            for key, now in _confirmed.items():
                _make(key).heard_system(now)
        finally:
            _confirmed.clear()
            _ready = True  # never left loading (R58-2)


def flush_all() -> None:
    """Every table's dirty rows to the sink (a flush)."""
    for state in known():
        state.flush()


def set_sink(sink: Callable[[Write], bool] | None) -> None:
    global _sink
    _sink = sink


def clear() -> None:
    """Forget every system, and the store's state (tests, harnesses)."""
    global _ready, _sink, _deletion_serial
    with _registry_lock:
        _systems.clear()
        _confirmed.clear()
        _deleted.clear()
        _deletion_serial = 0
        _ready = True
        _sink = None
