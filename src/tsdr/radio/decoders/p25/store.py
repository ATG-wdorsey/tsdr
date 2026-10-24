"""The P25 database (DESIGN-M4b section 6): the systems, their sites and talkgroups saved in `p25.sqlite3` in the config
directory, so follow choices, names and what was learned outlive a restart.

**Memory is the truth; the file mirrors it** (6.2). At the first P25 decoder the store's thread loads the whole file
once (the systems' tables built and published together: `systems.loaded`), and afterwards the decoder and the panel read
and write memory only. Every change reaches the file through one ordered queue (6.3): the user's changes as they are
made (ops, each with the row's value taken under its system's lock), what the decoder heard and learned in flushes
(every 60 s while the queue is empty, when P25 mode is left, and at exit). Each queue item is one transaction of one
statement per kind (`INSERT ... SELECT ... FROM json_each(?)`), so SQLite steps once and the GIL is held only to build
the text.

**One writer per file** (R44-1): the first tsdr takes `p25.sqlite3.lock`; another loads the file read-only and never
writes it. **Fail safe** (6.5): a file that can't be read (corrupt, a newer schema, not ours) is never written, moved or
deleted; tsdr then runs from memory and says so. **Enabled only by the app's startup** (`enable`), never by a decoder
made in a test or a harness (DISABLED), and never under `TSDR_REDACT_UNIT_IDS=1` (9.3).

States (Table D): disabled, idle (enabled, not opened), loading, ready (the writer), read_only, failed.
"""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import gc
import json
import logging
import os
import queue
import re
import sqlite3
import threading
import time
from bisect import bisect_right
from collections.abc import Callable
from pathlib import Path

from tsdr.radio.decoders.p25 import systems, units
from tsdr.radio.decoders.p25.systems import Site, SystemState, Talkgroup, Unit, Write, ms

logger = logging.getLogger(__name__)

FILE = "p25.sqlite3"
SCHEMA_VERSION = 3  # 2 (M4b3): the systems' priority and the units table; 3 (M4c): the sites' imported fields and
# the systems' names
# rows per read statement (R49-1; 2,500 since round 58's fixes: a page of the widest rows parsed in one call held the
# GIL about 60 ms)
PAGE_ROWS = 2_500
# units per read statement (their own pages, column by column: a page of 10,000 of the widest parsed and checked in
# about 20 ms; few statements, as each costs the store's thread a wait for the GIL beside a busy pipeline)
UNIT_PAGE_ROWS = 10_000
READ_AHEAD = 1 << 20  # bytes per read of the file's pass in order before the load
FLUSH_EVERY_S = 60.0
BUSY_NOTICE_S = 5.0  # a user's change not committed for this long is shown as not saved yet (R44-5)
EXIT_WAIT_S = 2.0
BUSY_TIMEOUT_S = 2.0  # SQLite's busy timeout (6.1); also the longest the migration's backup waits for a lock (R77-1)
_BACKUP_POLL_S = 0.05  # the backup's tries at a lock taken by another program, and its check for an exit, this often
_BACKOFF_S = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
_TRANSIENT = {5, 6}  # SQLITE_BUSY, SQLITE_LOCKED (primary result codes)
# a read that failed for want of writing beside the file (its `-shm`): SQLITE_READONLY, SQLITE_IOERR, SQLITE_CANTOPEN
_CANT_WRITE_BESIDE = {8, 10, 14}
ANOTHER_TSDR = "another tsdr has it"

_UNITS = """
CREATE TABLE units (
    wacn INTEGER NOT NULL, sysid INTEGER NOT NULL, unit INTEGER NOT NULL,
    first_seen INTEGER, last_seen INTEGER, transmissions INTEGER NOT NULL,
    last_group INTEGER, last_aff_group INTEGER, last_rfss INTEGER, last_site INTEGER,
    alias TEXT, watch INTEGER NOT NULL,
    PRIMARY KEY (wacn, sysid, unit)
);
"""
_SCHEMA = (
    """
CREATE TABLE systems (
    wacn INTEGER NOT NULL, sysid INTEGER NOT NULL,
    follow_default INTEGER NOT NULL, follow_new INTEGER NOT NULL,
    first_heard INTEGER NOT NULL, last_heard INTEGER NOT NULL,
    nacs TEXT NOT NULL,
    priority INTEGER,
    name TEXT,
    PRIMARY KEY (wacn, sysid)
);
CREATE TABLE sites (
    wacn INTEGER NOT NULL, sysid INTEGER NOT NULL,
    site_sysid INTEGER NOT NULL, rfss INTEGER NOT NULL, site INTEGER NOT NULL,
    cc_hz INTEGER, adjacent INTEGER NOT NULL,
    first_heard INTEGER NOT NULL, last_heard INTEGER NOT NULL,
    name TEXT, county TEXT, nac INTEGER,
    control TEXT NOT NULL DEFAULT '', voice TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (wacn, sysid, site_sysid, rfss, site)
);
CREATE TABLE talkgroups (
    wacn INTEGER NOT NULL, sysid INTEGER NOT NULL, grp INTEGER NOT NULL,
    follow INTEGER,
    alias TEXT, name TEXT, description TEXT, mode TEXT, tag TEXT, category TEXT,
    first_heard INTEGER NOT NULL, last_heard INTEGER NOT NULL, calls INTEGER NOT NULL,
    seen_flagged INTEGER NOT NULL, seen_clear_flag INTEGER NOT NULL, seen_clear_voice INTEGER NOT NULL,
    flag_wrong INTEGER NOT NULL,
    keys TEXT NOT NULL, nacs TEXT NOT NULL,
    PRIMARY KEY (wacn, sysid, grp)
);
"""
    + _UNITS
)
# An older file migrated forward (6.5): each version's step from the one before, one transaction after a backup
_MIGRATIONS = {
    2: "ALTER TABLE systems ADD COLUMN priority INTEGER;" + _UNITS,
    3: "ALTER TABLE systems ADD COLUMN name TEXT;"
    + "".join(
        f"ALTER TABLE sites ADD COLUMN {c};"
        for c in ("name TEXT", "county TEXT", "nac INTEGER", "control TEXT NOT NULL DEFAULT ''",
                  "voice TEXT NOT NULL DEFAULT ''")
    ),
}  # fmt: skip
_COLUMNS = {
    "systems": (
        "wacn", "sysid", "follow_default", "follow_new", "first_heard", "last_heard", "nacs", "priority", "name",
    ),
    "sites": (
        "wacn", "sysid", "site_sysid", "rfss", "site", "cc_hz", "adjacent", "first_heard", "last_heard",
        "name", "county", "nac", "control", "voice",
    ),
    "talkgroups": (
        "wacn", "sysid", "grp", "follow", "alias", "name", "description", "mode", "tag", "category",
        "first_heard", "last_heard", "calls", "seen_flagged", "seen_clear_flag", "seen_clear_voice", "flag_wrong",
        "keys", "nacs",
    ),
    "units": (
        "wacn", "sysid", "unit", "first_seen", "last_seen", "transmissions", "last_group", "last_aff_group",
        "last_rfss", "last_site", "alias", "watch",
    ),
}  # fmt: skip
_KEYS = {
    "systems": 2,
    "sites": 5,
    "talkgroups": 3,
    "units": 3,
}  # the primary key: the leading columns
# The columns' types as the load checks them (SQLite doesn't enforce a declared type: R58-2): every other column is an
# integer, NOT NULL unless named here
_TEXT = {
    "nacs",
    "alias",
    "name",
    "description",
    "mode",
    "tag",
    "category",
    "keys",
    "county",
    "control",
    "voice",
}
_NULLABLE = {"cc_hz", "follow", "alias", "name", "description", "mode", "tag", "category", "priority", "first_seen",
             "last_seen", "last_group", "last_aff_group", "last_rfss", "last_site", "county", "nac"}  # fmt: skip


def _columns(table: str, version: int) -> tuple[str, ...]:
    """A table's columns in a file of schema `version`: version 1 (M4b2's) has no priority and no units table; version 2
    (M4b3's) no system name and no site's imported fields."""
    if table == "units" and version < 2:
        return ()
    if table == "systems" and version < 3:
        return _COLUMNS[table][: -1 if version == 2 else -2]
    if table == "sites" and version < 3:
        return _COLUMNS[table][:9]
    return _COLUMNS[table]


# The forms of the `keys` and `nacs` texts tsdr writes: "alg,kid,ms;..." and "nac,ms;..." (ASCII digits; a time may be
# negative). Every field's digits are bounded, so whatever they admit converts and divides (R62-1: a time of 312 digits
# overflowed the float in `key_list`): an algorithm or a NAC 1-5 digits, a key ID 1-10, a time 1-16 (tsdr writes 13)
_KEY = r"[0-9]{1,5},[0-9]{1,10},-?[0-9]{1,16}"
_NAC = r"[0-9]{1,5},-?[0-9]{1,16}"
_KEYS_FORM = re.compile(rf"(?:{_KEY}(?:;{_KEY})*)?")
_NACS_FORM = re.compile(rf"(?:{_NAC}(?:;{_NAC})*)?")
# a site's channels: "hz;hz;..." (the import's 136-1,000 MHz: at most 10 digits)
_CHANNELS_FORM = re.compile(r"(?:[0-9]{1,10}(?:;[0-9]{1,10})*)?")


def _upsert(table: str) -> str:
    """One statement for many rows: a JSON array of row arrays (R48-1; `WHERE true`: SQLite's rule for an upsert after a
    SELECT, R49-3)."""
    cols = _COLUMNS[table]
    key = cols[: _KEYS[table]]
    picks = ", ".join(f"value->>{i}" for i in range(len(cols)))
    sets = ", ".join(f"{c} = excluded.{c}" for c in cols[len(key) :])
    return (
        f"INSERT INTO {table} ({', '.join(cols)}) SELECT {picks} FROM json_each(?) WHERE true "
        f"ON CONFLICT ({', '.join(key)}) DO UPDATE SET {sets}"
    )


_SQL = {t: _upsert(t) for t in _COLUMNS}
_DELETE = "DELETE FROM talkgroups WHERE wacn = ? AND sysid = ? AND grp IN (SELECT value FROM json_each(?))"
_DELETE_UNITS = (
    "DELETE FROM units WHERE wacn = ? AND sysid = ? AND unit IN (SELECT value FROM json_each(?))"
)
_DELETE_SITES = (
    "DELETE FROM sites WHERE wacn = ? AND sysid = ? AND (site_sysid, rfss, site) IN "
    "(SELECT value->>0, value->>1, value->>2 FROM json_each(?))"
)
_CLEAR_OVERRIDES = "UPDATE talkgroups SET follow = NULL WHERE wacn = ? AND sysid = ?"


def _type_check(table: str, cols: tuple[str, ...]) -> str:
    """One statement: the key of the first row with a column of the wrong type, if any (run in SQLite: the GIL is
    released meanwhile)."""
    bad = []
    for c in cols:
        kinds = ["'text'" if c in _TEXT else "'integer'"] + (["'null'"] if c in _NULLABLE else [])
        bad.append(f"typeof({c}) NOT IN ({', '.join(kinds)})")
    return f"SELECT {', '.join(cols[: _KEYS[table]])} FROM {table} WHERE {' OR '.join(bad)} LIMIT 1"


# A page of the load's units (`_parse`): UNIT_PAGE_ROWS of every system's in key order, each column an array of its
# values as the file holds them; their types checked on the arrays (the GIL held 40 ms for 100,000, where SQLite's
# `typeof` on every column took 190 ms)
_UNITS_PAGE = (
    f"SELECT json_array({', '.join(f'json_group_array({c})' for c in _COLUMNS['units'])}) "
    "FROM (SELECT * FROM units @WHERE@ ORDER BY wacn, sysid, unit LIMIT ?)"
)
_UNITS_PAGE, _UNITS_PAGE_AFTER = (
    _UNITS_PAGE.replace("@WHERE@ ", ""),
    _UNITS_PAGE.replace("@WHERE@", "WHERE (wacn, sysid, unit) > (?, ?, ?)"),
)
_UNIT_TYPES = tuple(
    frozenset({str if c in _TEXT else int} | ({type(None)} if c in _NULLABLE else set()))
    for c in _COLUMNS["units"]
)
assert _COLUMNS["units"][2:] == Unit._fields
_FIRST_SEEN, _LAST_SEEN, _WATCH = (
    Unit._fields.index(f) for f in ("first_seen", "last_seen", "watch")
)


def _where(table: str, key: list | tuple) -> str:
    """A row's key as the panel shows it (WACN BEE00 SYS 2A1 TG 1001), for a load error's reason; a key of the wrong
    type as it is."""
    if not all(type(v) is int for v in key):
        return f"{table} {tuple(key)!r}"
    where = f"WACN {key[0]:05X} SYS {key[1]:03X}"
    if table == "talkgroups":
        return f"{where} TG {key[2]}"
    if table == "sites":
        return f"{where} site {key[2]:03X}-{key[3]}-{key[4]}"
    return where


def _talkgroup_values(key: tuple[int, int], r: Talkgroup) -> list:
    return [
        *key, r.group, None if r.follow is None else int(r.follow), r.alias, r.name, r.description, r.mode, r.tag,
        r.category, ms(r.first_heard), ms(r.last_heard), r.calls, int(r.seen_flagged), int(r.seen_clear_flag),
        int(r.seen_clear_voice), int(r.flag_wrong), r.keys, r.nacs,
    ]  # fmt: skip


def _channels(hz: tuple[int, ...]) -> str:
    return ";".join(map(str, hz))


def _hz(text: str) -> tuple[int, ...]:
    return tuple(int(f) for f in text.split(";")) if text else ()


def _site_rows(key: tuple[int, int], sites) -> list[list]:
    return [
        [
            *key, s.sysid, s.rfss, s.site, s.cc_hz, int(s.adjacent), ms(s.first_heard), ms(s.last_heard), s.name,
            s.county, s.nac, _channels(s.control), _channels(s.voice),
        ]
        for s in sites
    ]  # fmt: skip


def _statements(w: Write) -> list[tuple[str, tuple]]:
    """A write as SQL statements, each one step."""
    if w.kind == "tg":
        rows = [_talkgroup_values(w.key, r) for r in w.rows]
        return [(_SQL["talkgroups"], (json.dumps(rows),))]
    if w.kind == "tg_delete":
        return [(_DELETE, (*w.key, json.dumps(list(w.rows))))]
    if w.kind in ("system", "all", "site_import"):
        s = w.rows[0]
        row = [
            *w.key, int(s.follow_default), int(s.follow_new), ms(s.first_heard), ms(s.last_heard), s.nacs, s.priority,
            s.name,
        ]  # fmt: skip
        out: list[tuple[str, tuple]] = [(_SQL["systems"], (json.dumps([row]),))]
        if w.kind == "all":
            out.append((_CLEAR_OVERRIDES, w.key))
        # a sites import: one transaction, the system's row, its sites, their deletes (R91-1)
        if w.kind == "site_import":
            _, sites, gone = w.rows
            if sites:
                out.append((_SQL["sites"], (json.dumps(_site_rows(w.key, sites)),)))
            if gone:
                out.append((_DELETE_SITES, (*w.key, json.dumps([list(k) for k in gone]))))
        return out
    if w.kind == "sites":
        return [(_SQL["sites"], (json.dumps(_site_rows(w.key, w.rows)),))]
    if w.kind == "site_delete":
        return [(_DELETE_SITES, (*w.key, json.dumps([list(k) for k in w.rows])))]
    if w.kind == "system_delete":  # children first (I29), one transaction (DESIGN-M4c section 8)
        return [
            (f"DELETE FROM {table} WHERE wacn = ? AND sysid = ?", w.key)
            for table in ("units", "talkgroups", "sites", "systems")
        ]
    if w.kind == "units":
        rows = [
            [
                *w.key, u.unit, None if u.first_seen is None else ms(u.first_seen),
                None if u.last_seen is None else ms(u.last_seen), u.transmissions, u.last_group, u.last_aff_group,
                u.last_rfss, u.last_site, u.alias, int(u.watch),
            ]
            for u in w.rows
        ]  # fmt: skip
        return [(_SQL["units"], (json.dumps(rows),))]
    if w.kind == "unit_delete":
        return [(_DELETE_UNITS, (*w.key, json.dumps(list(w.rows))))]
    raise ValueError(f"unknown write {w.kind}")


class _Item:
    """A queue item: one transaction."""

    __slots__ = ("writes", "user", "queued")

    def __init__(self, writes: list[Write], user: int, queued: float) -> None:
        self.writes = writes
        self.user = user  # how many user ops it carries
        self.queued = queued


_STOP = object()
_LOAD = object()


class LoadError(Exception):
    pass


class P25Store:
    def __init__(
        self, directory: Path, *, threaded: bool = True, clock: Callable[[], float] = time.monotonic
    ) -> None:
        # absolute, so the lock, the reader and the writer name one file whatever the working directory (R63-1)
        self.directory = Path(directory).absolute()
        self.path = self.directory / FILE
        self.state = "idle"
        self.reason: str | None = None  # why read_only or failed
        self.accepted = 0  # user ops accepted (in memory)
        self.committed = 0  # of those, committed to the file
        # user ops not saved by design: read_only, failed, or held at an exit during the load
        self.unsaved = 0
        self.last_write: float | None = None  # wall time of the last commit
        self._threaded = threaded
        self._clock = clock
        self._queue: queue.Queue[object] = queue.Queue()
        self._pending: list[
            _Item
        ] = []  # items queued and not committed (the store's thread; for the busy notice)
        self._lock = threading.Lock()  # guards the counters and `_pending`
        self._lock_fd: int | None = None
        self._db: sqlite3.Connection | None = None
        self._thread: threading.Thread | None = None
        self._last_flush = clock()
        self._noticed = False  # the "not saved" notice given once
        self._closed = False
        self._published = False  # the load's tables published (`systems.loaded`)

    # --- the main thread's ---

    def open(self) -> None:
        """At the first P25 decoder (Table D): take the writer's lock or go read-only, then load on the store's thread.
        Nothing exists in memory until the load is done."""
        with self._lock:
            if self.state != "idle":
                return
            self.state = "loading"
        systems.loading()
        self._queue.put(_LOAD)
        if self._threaded:
            self._thread = threading.Thread(target=self._run, name="p25_store", daemon=True)
            self._thread.start()

    def put(self, write: Write) -> bool:
        """A write from `systems` (under that system's lock: the queue keeps their order). Whether it was queued for
        the file."""
        with self._lock:
            if self.state != "ready":
                if write.user and self.state in ("read_only", "failed"):
                    self.unsaved += 1
                return False
            if write.user:
                self.accepted += 1
            item = _Item([write], int(write.user), self._clock())
            self._pending.append(item)
        self._queue.put(item)
        return True

    def flush(self) -> None:
        """A flush of what the decoder changed (leaving P25 mode, exit; any thread): the rows' values taken and queued
        under each system's lock (6.3)."""
        if self.state == "ready":
            systems.flush_all()

    def not_saved(self) -> int:
        """The user's changes accepted and not committed (and those that can't be, read-only or failed)."""
        with self._lock:
            return self.accepted - self.committed + self.unsaved

    def busy(self) -> int:
        """User changes queued more than BUSY_NOTICE_S ago and not committed (the panel's notice: R44-5)."""
        now = self._clock()
        with self._lock:
            return sum(i.user for i in self._pending if now - i.queued > BUSY_NOTICE_S)

    def notice(self) -> str | None:
        """Once: why the user's changes aren't saved (read-only, failed)."""
        if self.state not in ("read_only", "failed") or self._noticed:
            return None
        self._noticed = True
        return self.header()

    def header(self) -> str | None:
        """The panel's line about the database, when there is something to say."""
        if self.state == "loading":
            return "P25 database loading"
        if self.state == "read_only":
            return f"P25 database read-only: {self.reason}; changes not saved"
        if self.state == "failed":
            return f"P25 database not used: {self.reason}; changes not saved"
        n = self.busy()
        if n:
            return f"P25: {n} change{'s' if n != 1 else ''} not saved yet (database busy)"
        return None

    def shutdown(self, timeout: float = EXIT_WAIT_S) -> int:
        """At exit, after the decoders are closed (their calls logged, their flushes queued): the final flush, waited on
        for `timeout` at most, the lock released. The user's changes not saved, logged and returned (Table D)."""
        if self._closed:
            return 0
        self._closed = True
        if (
            self.state == "ready"
        ):  # an exit during the load writes nothing: no change was accepted then (12.15b)
            systems.flush_all()
        self._queue.put(_STOP)
        if self._thread is not None:
            self._thread.join(timeout)
        elif not self._threaded:
            self.run_pending()
        n = self.not_saved()
        if n:
            logger.warning("p25_db_unsaved ops=%d state=%s", n, self.state)
        if self._thread is None or not self._thread.is_alive():
            self._close_db()
            self._release()
        return n

    # --- the store's thread ---

    def _run(self) -> None:
        while True:
            try:
                item: object = self._queue.get(timeout=1.0)
            except queue.Empty:
                item = None
            try:
                if item is None:
                    self.tick()
                elif not self._handle(item):
                    return
            except Exception as e:  # noqa: BLE001 - the store's thread must not die quietly (R58-2): any error in a
                # load, a commit or a flush fails the store as a write error does (Table D: FAILED, warned, counted)
                logger.error("p25_db_internal_error error=%r", e, exc_info=True)
                self._fail(f"internal error: {e!r}")

    def run_pending(self) -> None:
        """Without a thread (the sequence grid): handle everything queued now, in order."""
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if not self._handle(item):
                return

    def tick(self, now: float | None = None) -> None:
        """The periodic flush: every FLUSH_EVERY_S, only while the queue is empty (Table D)."""
        now = self._clock() if now is None else now
        if (
            self.state == "ready"
            and self._queue.empty()
            and now - self._last_flush >= FLUSH_EVERY_S
        ):
            self._do_flush(now)

    def _handle(self, item: object) -> bool:
        if item is _STOP:
            return False
        if item is _LOAD:
            self._load()
        elif isinstance(item, _Item):
            self._commit(item)
        return True

    def _do_flush(self, now: float) -> None:
        self._last_flush = now
        if self.state == "ready":
            systems.flush_all()  # into this queue: handled next

    def _commit(self, item: _Item) -> None:
        """One item, one transaction; a busy file retried without limit, anything else fails the store (6.5)."""
        tries = 0
        while self.state == "ready":
            db = self._db
            assert db is not None
            try:
                db.execute("BEGIN IMMEDIATE")
                try:
                    for w in item.writes:
                        for sql, args in _statements(w):
                            db.execute(sql, args)
                    db.execute("COMMIT")
                except BaseException:
                    with contextlib.suppress(sqlite3.Error):
                        db.execute("ROLLBACK")
                    raise
            except sqlite3.Error as e:
                code = getattr(e, "sqlite_errorcode", 0) & 0xFF
                if code in _TRANSIENT:
                    if tries == 0:
                        logger.warning("p25_db_busy error=%r", e)
                    time.sleep(_BACKOFF_S[min(tries, len(_BACKOFF_S) - 1)])
                    tries += 1
                    continue
                self._fail(f"write error: {e}")
                return
            with self._lock:
                self.committed += item.user
                with contextlib.suppress(ValueError):
                    self._pending.remove(item)
                self.last_write = time.time()
            if tries:
                logger.info("p25_db_busy_resolved tries=%d", tries)
            return

    def _fail(self, reason: str) -> None:
        with self._lock:
            self.state, self.reason = "failed", reason
            self.unsaved += self.accepted - self.committed
            self.accepted = self.committed
            self._pending.clear()
        systems.set_sink(self._not_saved)
        logger.warning("p25_db_failed reason=%r", reason)
        if not self._published:
            # failed during the load: empty tables published (6.5); the devices paused for it resume
            self._published = True
            systems.loaded({}, self._not_saved)
            _notify_load(None)

    def _not_saved(self, write: Write) -> bool:
        if write.user:
            with self._lock:
                self.unsaved += 1
        return False

    # --- opening and the load (6.1, 6.2) ---

    def _take_lock(self) -> str | None:
        """The writer's lock; None when taken, else why this tsdr is read-only."""
        try:
            fd = os.open(self.directory / f"{FILE}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as e:
            return f"can't write the config directory ({e.strerror})"
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return ANOTHER_TSDR
        self._lock_fd = fd
        return None

    def _release(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)  # the lock goes with it
            self._lock_fd = None

    def _close_db(self) -> None:
        if self._db is not None:
            with contextlib.suppress(sqlite3.Error):
                self._db.close()
            self._db = None

    def _read_file(
        self, writer: bool, alone: bool
    ) -> tuple[int, dict[tuple[int, int], SystemState]]:
        """The file checked and read whole through one read-only connection before the writer opens it (R58-2: never
        touched if damaged): its schema version (0: none yet) and its systems' tables. LoadError for a file that must
        not be touched. `writer`: this tsdr writes it (an older schema then gets the full check before its migration).
        `alone`: no other tsdr holds the writer's lock (so none writes the file meanwhile)."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0, {}
        # Read through once, in order, so the page reads below find it cached: after a reboot SQLite's own reads, page
        # by page out of order, took 1.2 s for the envelope's widest file, against 0.07 s for this pass (the GIL
        # released)
        with open(self.path, "rb") as f:
            while f.read(READ_AHEAD):
                pass
        # the literal path encoded (R63-1: unencoded, a `%2D`, `#` or `?` in the directory's name made SQLite open
        # another file than the lock's and the writer's)
        uri = f"{self.path.as_uri()}?mode=ro"
        try:
            return self._read_uri(uri, writer)
        except LoadError as e:
            cause = e.__cause__
            code = getattr(cause, "sqlite_errorcode", None)
            if (
                not alone
                or code is None
                or code & 0xFF not in _CANT_WRITE_BESIDE
                or not self._wal_empty()
            ):
                raise
            # R76-1: a WAL file is read through its `-shm`, which SQLite must create (a read-only directory) or grow (a
            # full disk) even to read. The file a clean exit left is whole and current without it (no `-wal`), and
            # nobody else writes it: read as immutable (SQLite's answer, wal.html "Read-only databases")
            logger.warning("p25_db_read_immutable reason=%r", str(e))
            return self._read_uri(f"{uri}&immutable=1", writer)

    def _wal_empty(self) -> bool:
        try:
            return self.path.with_name(self.path.name + "-wal").stat().st_size == 0
        except FileNotFoundError:
            return True

    def _read_uri(self, uri: str, writer: bool) -> tuple[int, dict[tuple[int, int], SystemState]]:
        try:
            db = sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_S, isolation_level=None)
        except sqlite3.Error as e:
            raise LoadError(f"unreadable ({e})") from e
        try:
            version = self._check(db, writer)
            return version, self._read(db, version) if version else {}
        finally:
            db.close()  # the snapshot released

    def _check(self, db: sqlite3.Connection, writer: bool) -> int:
        """The file's integrity and schema version, checked first; it begins the one read transaction the whole load
        reads in (R63-2: page by page, a second tsdr's load mixed commits the writer made meanwhile)."""
        try:
            db.execute("BEGIN")
            ok = db.execute("PRAGMA quick_check").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            tables = db.execute("SELECT count(*) FROM sqlite_schema").fetchone()[0]
        except sqlite3.Error as e:
            raise LoadError(f"unreadable ({e})") from e
        if ok != "ok":
            raise LoadError("damaged (quick_check)")
        if version > SCHEMA_VERSION:
            raise LoadError(f"a newer tsdr's (schema {version})")
        if version == 0 and tables:
            raise LoadError("not a tsdr P25 database")
        if writer and version < SCHEMA_VERSION:
            # to be migrated: the full check first (R45-3), as a migration rewrites the file; a read-only tsdr never
            # migrates, so it checks as before (L75-2)
            try:
                ok = db.execute("PRAGMA integrity_check").fetchone()[0]
            except sqlite3.Error as e:
                raise LoadError(f"unreadable ({e})") from e
            if ok != "ok":
                raise LoadError("damaged (integrity_check)")
        return int(version)

    def _connect(self, version: int) -> sqlite3.Connection:
        """The writer's connection: the file made (mode 0600) and its schema written when new; an older schema migrated
        forward after a backup (6.5); WAL."""
        if not self.path.exists():
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        db = sqlite3.connect(
            self.path, isolation_level=None, timeout=BUSY_TIMEOUT_S, check_same_thread=False
        )
        try:
            if 0 < version < SCHEMA_VERSION:
                self._backup(db, version)  # before anything changes the file (6.1's opening order)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            if version == 0:  # one transaction: the tables and the version together
                db.executescript(
                    f"BEGIN IMMEDIATE;{_SCHEMA}PRAGMA user_version={SCHEMA_VERSION};COMMIT;"
                )
            elif (
                version < SCHEMA_VERSION
            ):  # one transaction: every step and the new version together
                steps = "".join(_MIGRATIONS[v] for v in range(version + 1, SCHEMA_VERSION + 1))
                db.executescript(
                    f"BEGIN IMMEDIATE;{steps}PRAGMA user_version={SCHEMA_VERSION};COMMIT;"
                )
                logger.info("p25_db_migrated schema_from=%d schema_to=%d", version, SCHEMA_VERSION)
        except sqlite3.Error, OSError:
            if db.in_transaction:
                with contextlib.suppress(sqlite3.Error):
                    db.execute("ROLLBACK")
            db.close()
            raise
        return db

    def _backup(self, db: sqlite3.Connection, version: int) -> None:
        """The file as it is, copied by SQLite's backup API (its WAL's committed contents included) to
        `p25.sqlite3.v<N>.bak`, private before any data is in it (it holds what the file does: R46-13). A lock held by
        another program is waited on for BUSY_TIMEOUT_S at most, and an exit ends the wait (R77-1): the API itself
        retries a lock without limit, which kept a file read whole from being published."""
        backup = self.directory / f"{FILE}.v{version}.bak"
        with contextlib.suppress(FileNotFoundError):
            backup.unlink()  # an earlier one (a link itself, never what it points to: R75-2)
        deadline = time.monotonic() + BUSY_TIMEOUT_S

        def waited(status: int, _remaining: int, _pages: int) -> None:
            if status & 0xFF in _TRANSIENT and (self._closed or time.monotonic() >= deadline):
                raise sqlite3.OperationalError(
                    "the exit came during the backup"
                    if self._closed
                    else "database is locked (at the backup)"
                )

        try:
            os.close(os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
            copy = sqlite3.connect(backup, timeout=_BACKUP_POLL_S)
            try:
                db.execute(f"PRAGMA busy_timeout={int(_BACKUP_POLL_S * 1000)}")
                db.backup(copy, progress=waited, sleep=_BACKUP_POLL_S)
            finally:
                copy.close()
                db.execute(f"PRAGMA busy_timeout={int(BUSY_TIMEOUT_S * 1000)}")
        except sqlite3.Error, OSError:
            with contextlib.suppress(OSError):
                backup.unlink()  # a copy cut short isn't one
            raise
        logger.info("p25_db_backup schema=%d", version)

    def _load(self) -> None:
        """One phase (R47-1): every table read, the systems' tables built, then published at once; the collector paused
        meanwhile and the result frozen (R47-3, R48-6). Run by the store's thread."""
        t0 = time.monotonic()
        why_ro = self._take_lock()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            try:
                version, tables = self._read_file(
                    writer=why_ro is None, alone=why_ro != ANOTHER_TSDR
                )
            except (LoadError, sqlite3.Error, OSError) as e:
                # nothing trustworthy read: memory starts empty
                self.state, self.reason = "failed", str(e)
                logger.warning("p25_db_failed reason=%r", self.reason)
                tables, sink = {}, self._not_saved
            else:
                if why_ro is None:
                    try:
                        self._db = self._connect(version)
                    except (sqlite3.Error, OSError) as e:
                        # read whole, but it can't be written (a full disk at the migration's backup, a lock held by
                        # another program, ...): what was read stays in memory, and the file as it was (R75-1; Table D's
                        # read-only rule: "migrated in memory only, never written")
                        self._release()
                        why_ro = f"can't write it ({e})"
                        logger.warning("p25_db_unwritable reason=%r", why_ro)
                if why_ro is None:
                    self.state, sink = "ready", self.put
                else:
                    self.state, self.reason, sink = "read_only", why_ro, self._not_saved
            gc.freeze()
        finally:
            if was_enabled:
                gc.enable()
        self._published = True
        try:
            systems.loaded(tables, sink)
        finally:
            _notify_load(None)  # the paused devices resume, whatever publishing raised (L1)
        self._last_flush = self._clock()
        logger.info(
            "p25_db_loaded state=%s systems=%d talkgroups=%d seconds=%.3f",
            self.state,
            len(tables),
            sum(len(s) for s in tables.values()),
            time.monotonic() - t0,
        )

    def _read(self, db: sqlite3.Connection, version: int) -> dict[tuple[int, int], SystemState]:
        """Every table checked, then read in keyset pages of PAGE_ROWS rows, one statement each (R48-1, R49-1); a child
        row whose system has no row is logged and skipped (R48-2). A value of the wrong type or form is LoadError: the
        file's content is external data (bit rot, a hand edit), checked before anything uses it (R58-2)."""
        for table in _COLUMNS:
            cols = _columns(table, version)
            if not cols or table == "units":
                continue  # not in this version's file; the units: checked page by page as they are read (_parse)
            bad = db.execute(_type_check(table, cols)).fetchone()
            if bad is not None:
                raise LoadError(
                    f"damaged: {_where(table, bad)} holds a value of the wrong type ({table})"
                )
        try:
            return self._parse(db, version)
        except (ValueError, TypeError, IndexError, ArithmeticError) as e:
            # a backstop: the checks above leave nothing to fail
            raise LoadError(f"damaged: {e}") from e

    def _parse(self, db: sqlite3.Connection, version: int) -> dict[tuple[int, int], SystemState]:
        tables: dict[tuple[int, int], SystemState] = {}
        new = tuple.__new__
        keys_ok, nacs_ok = _KEYS_FORM.fullmatch, _NACS_FORM.fullmatch
        for r in self._pages(db, "systems", _columns("systems", version)):
            if not nacs_ok(r[6]):
                raise LoadError(f"damaged: {_where('systems', r[:2])} has NACs {r[6][:40]!r}")
            state = SystemState(r[0], r[1])
            state.in_file = True
            state.follow_default, state.follow_new = bool(r[2]), bool(r[3])
            state.first_heard, state.last_heard = r[4] / 1000, r[5] / 1000
            state.priority = r[7] if len(r) > 7 else None  # version 1: none
            state.name = r[8] if len(r) > 8 else None  # versions 1-2: none
            for part in r[6].split(";"):
                if part:
                    n, t = part.split(",")
                    state.nacs[int(n)] = int(t) / 1000
            tables[(r[0], r[1])] = state
        orphans: dict[str, int] = {}
        sites: dict[tuple[int, int], list[Site]] = {}
        channels_ok = _CHANNELS_FORM.fullmatch
        for r in self._pages(db, "sites", _columns("sites", version)):
            if (r[0], r[1]) not in tables:
                orphans["sites"] = orphans.get("sites", 0) + 1
                continue
            heard = (r[2], r[3], r[4], r[5], bool(r[6]), r[7] / 1000, r[8] / 1000)
            if len(r) == 9:  # versions 1-2: heard only
                site = Site(*heard)
            else:
                if (
                    not channels_ok(r[12])
                    or not channels_ok(r[13])
                    or not (r[11] is None or 0 <= r[11] < 1 << 12)
                ):
                    raise LoadError(
                        f"damaged: {_where('sites', r[:5])} has NAC {r[11]!r}, channels {r[12][:40]!r} {r[13][:40]!r}"
                    )
                site = Site(*heard, r[9], r[10], r[11], _hz(r[12]), _hz(r[13]))
            sites.setdefault((r[0], r[1]), []).append(site)
        for system, rows in sites.items():
            tables[system].loaded_sites(rows)
        has_key = systems._has_key
        for r in self._pages(db, "talkgroups", _COLUMNS["talkgroups"]):
            owner = tables.get((r[0], r[1]))
            if owner is None:
                orphans["talkgroups"] = orphans.get("talkgroups", 0) + 1
                continue
            if not keys_ok(r[17]) or not nacs_ok(r[18]):
                raise LoadError(
                    f"damaged: {_where('talkgroups', r[:3])} has keys {r[17][:40]!r}, NACs {r[18][:40]!r}"
                )
            row = new(
                Talkgroup,
                (
                    r[2], None if r[3] is None else bool(r[3]), r[4], r[5], r[6], r[7], r[8], r[9],
                    r[10] / 1000, r[11] / 1000, r[12], bool(r[13]), bool(r[14]), bool(r[15]), bool(r[16]),
                    r[17], r[18], has_key(r[17]),
                ),
            )  # fmt: skip
            owner.loaded(row)
        after: list | None = None
        while version >= 2:
            # 100,000 units in the envelope: few statements (beside a busy pipeline each waits for the GIL), each
            # column an array, checked and converted column by column and the units made in C (map, zip)
            if after is None:
                (text,) = db.execute(_UNITS_PAGE, (UNIT_PAGE_ROWS,)).fetchone()
            else:
                (text,) = db.execute(_UNITS_PAGE_AFTER, (*after, UNIT_PAGE_ROWS)).fetchone()
            cols = json.loads(text)
            for col, ok in zip(cols, _UNIT_TYPES, strict=True):
                if (
                    not set(map(type, col)) <= ok
                ):  # `_type_check`'s rule, as the talkgroups' (R58-2)
                    i = next(i for i, v in enumerate(col) if type(v) not in ok)
                    key = [cols[0][i], cols[1][i], cols[2][i]]
                    raise LoadError(
                        f"damaged: {_where('units', key)} holds a value of the wrong type (units)"
                    )
            fields = cols[2:]  # `Unit`'s, as memory holds them: times in seconds, watch a bool
            for i in (_FIRST_SEEN, _LAST_SEEN):
                fields[i] = [None if t is None else t / 1000 for t in fields[i]]
            fields[_WATCH] = list(map(bool, fields[_WATCH]))
            keys = list(zip(cols[0], cols[1], strict=True))
            lo, n = 0, len(keys)
            while lo < n:
                hi = bisect_right(
                    keys, keys[lo], lo
                )  # this system's units: the page is in key order
                owner = tables.get(keys[lo])
                if owner is None:
                    orphans["units"] = orphans.get("units", 0) + hi - lo
                else:
                    owner.loaded_units([f[lo:hi] for f in fields])
                lo = hi
            if n < UNIT_PAGE_ROWS:
                break
            after = [*keys[-1], fields[0][-1]]
        for table, n in orphans.items():
            logger.warning("p25_db_orphan table=%s rows=%d", table, n)
        return tables

    @staticmethod
    def _pages(db: sqlite3.Connection, table: str, cols: tuple[str, ...]):
        """The table's rows (`cols`) as lists, PAGE_ROWS per statement, by its key."""
        key = cols[: _KEYS[table]]
        last: list | None = None
        while True:
            where = f"WHERE ({', '.join(key)}) > ({', '.join('?' * len(key))})" if last else ""
            sql = (
                f"SELECT json_group_array(json_array({', '.join(cols)})) FROM "
                f"(SELECT * FROM {table} {where} ORDER BY {', '.join(key)} LIMIT {PAGE_ROWS})"
            )
            (text,) = db.execute(sql, last or ()).fetchone()
            rows = json.loads(text)
            yield from rows
            if len(rows) < PAGE_ROWS:
                return
            last = rows[-1][: len(key)]


# --- the process's store ---

_store: P25Store | None = None
# Told of a device whose P25 decoder runs while the store loads (its first batch: to be paused), and with None when the
# load ends (the store's thread: resume them) (DESIGN-M4c 12.15b)
_load_listeners: list[Callable[[str | None], None]] = []


def add_load_listener(listener: Callable[[str | None], None]) -> None:
    _load_listeners.append(listener)


def remove_load_listener(listener: Callable[[str | None], None]) -> None:
    with contextlib.suppress(ValueError):
        _load_listeners.remove(listener)


def running(device_id: str | None) -> None:
    """A P25 decoder's first batch on `device_id`: its device paused if the store is loading."""
    if device_id and _store is not None and _store.state == "loading":
        _notify_load(device_id)


def _notify_load(device_id: str | None) -> None:
    for listener in list(_load_listeners):
        listener(device_id)


def enable(directory: Path) -> P25Store | None:
    """The app's startup (TUI and headless): the store for the config directory, opened at the first P25 decoder. Not
    under TSDR_REDACT_UNIT_IDS=1 (9.3)."""
    global _store
    if units.redacted():
        return None
    if _store is None:
        _store = P25Store(directory)
        atexit.register(_store.shutdown)  # a backstop: the app's exit calls `shutdown` first
    return _store


def get() -> P25Store | None:
    return _store


def started() -> None:
    """A P25 decoder came into service: the store opens (and loads) if it is enabled and not yet open."""
    if _store is not None:
        _store.open()


def flush() -> None:
    if _store is not None:
        _store.flush()


def shutdown() -> int:
    return _store.shutdown() if _store is not None else 0


def set_store(store: P25Store | None) -> None:
    """Tests and the sequence grid: this store (or none) as the process's."""
    global _store
    _store = store
