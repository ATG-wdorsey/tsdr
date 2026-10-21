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

import re
import threading
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

from tsdr.radio.decoders.p25 import voice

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
    """A site the system's control channel named: its own (RFSS_STS_BCST), or an adjacent one (ADJ_STS_BCST, with the
    system ID it announced)."""

    sysid: int
    rfss: int
    site: int
    cc_hz: int | None
    adjacent: bool
    first_heard: float
    last_heard: float


class Write(NamedTuple):
    """One write for the store's queue, its values taken under the system's lock (6.3):
    - "tg": whole-row upserts of `rows` (Talkgroups);
    - "tg_delete": the talkgroups `rows` (their numbers) deleted;
    - "system": the system's row (`rows`: one `SystemRow`);
    - "all": the system's row, and every talkgroup's override cleared (`all`/`none`: one UPDATE);
    - "sites": upserts of `rows` (Sites)."""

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
        self._by_nac: dict[int, set[int]] = {}  # NAC -> the talkgroups heard on it
        # what the decoder changed since the last flush
        self._dirty: set[int] = set()
        self._dirty_sites: set[tuple[int, int, int]] = set()
        self._dirty_system = False
        # counts the changes that can change a name (the panel's name column is cached by it)
        self._names = 0
        self._name_width: tuple[int, int] | None = None
        # its row is in the file, or queued for it ahead of anything queued now (I29, R58-1)
        self.in_file = False

    # --- reads (any thread: one dict lookup of an immutable row) ---

    def get(self, group: int) -> Talkgroup | None:
        return self._rows.get(group)

    def follows(self, group: int) -> bool:
        row = self._rows.get(group)
        if row is None:
            return self.follow_new
        return self.follow_default if row.follow is None else row.follow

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

    def system_row(self) -> SystemRow:
        return SystemRow(
            self.follow_default,
            self.follow_new,
            self.first_heard,
            self.last_heard,
            _nac_text(self.nacs),
            self.priority,
        )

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

    def heard_site(
        self, sysid: int, rfss: int, site: int, cc_hz: int | None, adjacent: bool, now: float
    ) -> None:
        """A site its control channel names: its own, or an adjacent one. Saved when it is new, or its channel or kind
        changed, or every minute it stays heard (the last heard time)."""
        key = (sysid, rfss, site)
        with self._lock:
            old = self.sites.get(key)
            if old is None:
                new = Site(sysid, rfss, site, cc_hz, adjacent, now, now)
            else:
                new = old._replace(
                    cc_hz=cc_hz if cc_hz is not None else old.cc_hz,
                    adjacent=old.adjacent and adjacent,  # heard as its own once: its own
                    last_heard=max(old.last_heard, now),
                )
                if new[:5] == old[:5] and new.last_heard - old.last_heard < 60.0:
                    return  # nothing new to save yet
            self.sites[key] = new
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
            if self._dirty_system:
                self._op(Write("system", self.key, (self.system_row(),), False))
            if self._dirty_sites:
                self._op(
                    Write("sites", self.key, tuple(self.sites[k] for k in self._dirty_sites), False)
                )
            rows = tuple(self._rows[g] for g in self._dirty if g in self._rows)
            if rows:
                self._op(Write("tg", self.key, rows, False))
            self._dirty_system = False
            self._dirty_sites = set()
            self._dirty = set()

    def dirty(self) -> bool:
        return bool(self._dirty or self._dirty_sites or self._dirty_system)

    # --- the user's (main thread): each change made in memory and queued with the row's value (6.3) ---

    def _op(self, write: Write) -> None:
        """Under the lock: a write to the sink. A child row (a talkgroup, a site) is never queued before its system's
        row is in the file or queued ahead of it (I29): the store commits its queue in order, so the file never holds a
        child without its system, which the load would skip (R58-1: a kill before a new system's first flush lost the
        user's committed changes)."""
        sink = _sink
        if sink is None:
            return
        if write.kind in ("tg", "sites") and not self.in_file:
            self._dirty_system = False
            self.in_file = sink(Write("system", self.key, (self.system_row(),), False))
        queued = sink(write)
        if write.kind in ("system", "all") and queued:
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
                # off on the priority talkgroup clears it (Table C row 3), queued first: the file never holds an unfollowed
                # priority (a kill between the two writes)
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
        """The system's priority talkgroup, or none (Table C rows 8-9): the previous one is cleared; the new one's follow is
        turned on, its row made if it has none."""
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
        """Del (Table C row 10): the rows removed, their keys and NACs with them; a later hearing makes a new row with the
        defaults. A pending look stays (it isn't in the row: R46-13). The talkgroups that had a row."""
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

    # --- the load (the store's thread, before the table is published) ---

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
# False while the store loads (Table D): no table exists, the user's changes are held, and the systems the decoder
# confirms meanwhile get their tables at the load's end
_ready = True
_held: list[tuple[tuple[int, int], Callable[[SystemState], object]]] = []
_confirmed: dict[tuple[int, int], float] = {}
# The load was abandoned at an exit (R49-6): its held changes counted unsaved there, never applied (R58-4)
_abandoned = False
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


def user(key: tuple[int, int], op: Callable[[SystemState], object]) -> tuple[bool, object]:
    """A user's change to the system `key` (its table made if new; its row written first when the file hasn't it:
    `SystemState._op`): (True, what `op` returned), or (False, None) when the store is loading and the change is held,
    to be applied in order at the load's end (Table D)."""
    with _registry_lock:
        if not _ready:
            _held.append((key, op))
            return False, None
        return True, op(_make(key))


def known() -> list[SystemState]:
    with _registry_lock:
        return list(_systems.values())


def loading() -> None:
    """The store started its load: nothing exists until it is done."""
    global _ready, _abandoned
    with _registry_lock:
        _ready, _abandoned = False, False


def loaded(tables: dict[tuple[int, int], SystemState], sink: Callable[[Write], bool] | None) -> int:
    """The load's end (Table D "load done"): the tables published, a table made for each system confirmed meanwhile,
    and the user's changes held meanwhile applied in order, before any new change (under the registry's lock: a change
    made meanwhile waits for them). How many were held."""
    global _ready, _sink
    with _registry_lock:
        _systems.update(tables)
        _sink = sink
        for key, now in _confirmed.items():
            _make(key).heard_system(now)
        _confirmed.clear()
        held = list(_held)
        _held.clear()
        try:
            if not _abandoned:
                for key, op in held:
                    op(_make(key))
        finally:
            _ready = True  # never left loading, whatever an op raised (R58-2)
    return len(held)


def abandon_load() -> int | None:
    """An exit while the store loads (Table D, R49-6): how many changes were held, now never applied (the caller counts
    them unsaved), or None when the load has already published its tables (and applied them: R58-4)."""
    global _abandoned
    with _registry_lock:
        if _ready:
            return None
        _abandoned = True
        n = len(_held)
        _held.clear()
        return n


def flush_all() -> None:
    """Every table's dirty rows to the sink (a flush)."""
    for state in known():
        state.flush()


def set_sink(sink: Callable[[Write], bool] | None) -> None:
    global _sink
    _sink = sink


def held() -> int:
    """The user's changes held while the store loads."""
    return len(_held)


def clear() -> None:
    """Forget every system, and the store's hold (tests, harnesses)."""
    global _ready, _sink, _abandoned
    with _registry_lock:
        _systems.clear()
        _held.clear()
        _confirmed.clear()
        _ready = True
        _abandoned = False
        _sink = None
