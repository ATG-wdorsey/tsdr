"""The P25 database: what it saves comes back after a restart, every column of every table; a deleted talkgroup stays
deleted; a file it can't read is left as it is; a second tsdr on the same file only reads it; the user's changes made
while it loads are applied in order; the RadioReference import's parsing; the sites CSV and a re-import's replacement;
the migrations."""

import errno
import fcntl
import importlib
import os
import sqlite3
import sys
import threading
import time

import pytest

import tsdr.radio.decoders.p25 as p25_package
from tsdr.radio.decoders.p25 import rr_import, sites_import, systems
from tsdr.radio.decoders.p25 import store as p25store
from tsdr.radio.decoders.p25.systems import Talkgroup

A = (0xBEE00, 0x2A1)


@pytest.fixture(autouse=True)
def _clean():
    systems.clear()
    p25store.set_store(None)
    yield
    systems.clear()
    p25store.set_store(None)


def _open(path) -> p25store.P25Store:
    systems.clear()
    store = p25store.P25Store(path, threaded=False)
    p25store.set_store(store)
    store.open()
    store.run_pending()
    return store


def test_every_column_comes_back(tmp_path):
    store = _open(tmp_path)
    assert store.state == "ready"
    st = systems.confirm(A, 1_760_000_000.25)
    st.heard(1001, 1_760_000_001.125, True, True, 0x1A5)  # a fractional time
    st.heard(1001, 1_760_000_002.5, False, False, 0x293)
    st.learn(1001, 0x84, 7, 1_760_000_003.75, True, None)
    st.learn(1001, 0x80, 0, 1_760_000_004.0, True, None)  # clear on a flagged call: flag wrong
    st.clear_voice(1001, 1_760_000_004.0)
    st.heard_nac(0x1A5, 1_760_000_005.5)
    st.heard_site(0x2A1, 1, 4, 858_487_500, False, 1_760_000_005.5)
    st.heard_site(0x2A1, 1, 9, None, True, 1_760_000_005.5)
    systems.user(A, lambda s: s.set_follow(1001, False))
    systems.user(A, lambda s: s.set_alias(1001, "Fire Dispatch"))
    systems.user(A, lambda s: s.set_follow_new(False))
    parsed = rr_import.parse(
        b"Decimal,Hex,Alpha Tag,Mode,Description,Tag,Category\n1002,3ea,EMS,De,EMS Disp,EMS,County\n"
    )
    systems.user(A, lambda s: s.import_rows(parsed.rows, parsed.fields, None))
    # units: made-up IDs; 0 and the infrastructure's addresses aren't units
    st.unit_heard(1000001, 1_760_000_006.5, group=1001, transmission=True)
    st.unit_heard(1000001, 1_760_000_007.25, aff_group=1002, site=(1, 4))
    st.unit_heard(1000003, 1_760_000_007.5)
    st.unit_heard(0, 1_760_000_007.5)
    st.unit_heard(0xFFFFFC, 1_760_000_007.5)
    # named, never heard: a row, never seen
    systems.user(A, lambda s: s.set_unit_alias(1000002, "Medic 2"))
    systems.user(A, lambda s: s.set_unit_alias(1000001, "Engine 5"))
    # a sites import: site 1-4 heard and imported, 1-7 imported only with its NAC blank
    given = sites_import.parse(
        b"wacn,sysid,rfss,site,nac,name,county,control_channels_mhz,voice_channels_mhz,system_name\n"
        b"BEE00,2A1,1,4,1A5,North,Allegheny,858.4875;859.0125,851.0125;852.55,Test County\n"
        b"BEE00,2A1,1,7,,South,,154.2575,,\n"
    )[A]
    systems.user(A, lambda s: s.import_sites(given.sites, given.name))
    store.flush()
    store.run_pending()
    before = {r.group: r for r in st.rows()}
    units = st.units()
    assert [u.unit for u in units] == [1000001, 1000002, 1000003]
    sites = dict(st.sites)
    nacs = dict(st.nacs)
    assert store.shutdown() == 0

    _open(tmp_path)
    again = systems.get(*A)
    assert again is not None
    assert {r.group: r for r in again.rows()} == before
    assert again.sites == sites and again.nacs == nacs
    assert again.name == "Test County"
    assert again.sites[(0x2A1, 1, 4)][3:] == (
        858_487_500, False, 1_760_000_005.5, 1_760_000_005.5, "North", "Allegheny", 0x1A5,
        (858_487_500, 859_012_500), (851_012_500, 852_550_000),
    )  # fmt: skip
    south = again.sites[(0x2A1, 1, 7)]
    assert not south.heard and south.imported and south.nac is None and south.voice == ()
    assert (again.follow_default, again.follow_new) == (True, False)
    row = again.get(1001)
    assert row.follow is False and row.alias == "Fire Dispatch" and row.flag_wrong and row.has_key
    assert [k[:2] for k in row.key_list()] == [(0x84, 7), (0x80, 0)]
    assert row.key_list()[0][2] == 1_760_000_003.75
    assert again.get(1002).mode == "De" and again.get(1002).name == "EMS"
    assert again.groups_on(0x293) == [1001]
    assert again.units() == units
    u = again.unit(1000001)
    assert (u.first_seen, u.last_seen, u.transmissions) == (1_760_000_006.5, 1_760_000_007.25, 1)
    assert (u.last_group, u.last_aff_group, u.last_rfss, u.last_site, u.alias) == (
        1001,
        1002,
        1,
        4,
        "Engine 5",
    )
    assert again.unit(1000002).last_seen is None and again.unit(1000002).alias == "Medic 2"


def test_delete_stays_deleted_and_heard_again_starts_afresh(tmp_path):
    store = _open(tmp_path)
    st = systems.confirm(A, 1.0)
    st.heard(1001, 2.0, True, True, 0x1A5)
    st.learn(1001, 0x84, 7, 3.0, True, None)
    systems.user(A, lambda s: s.set_alias(1001, "x"))
    store.flush()
    store.run_pending()
    st.unit_heard(1000001, 2.0, group=1001, transmission=True)
    systems.user(A, lambda s: s.set_unit_alias(1000001, "Engine 5"))
    systems.user(A, lambda s: s.delete([1001]))
    st.heard(1001, 4.0, True, None, None)  # heard again after the delete: a new row
    systems.user(A, lambda s: s.delete_units([1000001]))
    st.unit_heard(1000001, 5.0)  # likewise a unit
    store.flush()
    store.run_pending()
    store.shutdown()
    _open(tmp_path)
    row = systems.get(*A).get(1001)
    assert row is not None and row.alias is None and row.keys == "" and row.first_heard == 4.0
    unit = systems.get(*A).unit(1000001)
    assert (
        unit is not None
        and unit.alias is None
        and unit.transmissions == 0
        and unit.first_seen == 5.0
    )


def test_a_file_it_cant_read_is_left_as_it_is(tmp_path):
    path = tmp_path / p25store.FILE
    path.write_bytes(b"SQLite format 3\x00" + b"\xff" * 4000)
    before = path.read_bytes()
    store = _open(tmp_path)
    assert store.state == "failed"
    systems.user(A, lambda s: s.set_follow(1001, False))  # in memory: not saved
    assert systems.get(*A).follows(1001) is False
    assert store.shutdown() == 1
    assert path.read_bytes() == before


def test_a_newer_schema_is_left_as_it_is(tmp_path):
    db = sqlite3.connect(tmp_path / p25store.FILE)
    db.execute("PRAGMA user_version = 99")
    db.execute("CREATE TABLE future (x)")
    db.commit()
    db.close()
    before = (tmp_path / p25store.FILE).read_bytes()
    assert _open(tmp_path).state == "failed"
    assert (tmp_path / p25store.FILE).read_bytes() == before


def test_a_second_tsdr_only_reads(tmp_path):
    first = _open(tmp_path)
    systems.user(A, lambda s: s.set_follow(1001, False))
    first.run_pending()
    tables = dict(systems._systems)
    second = p25store.P25Store(tmp_path, threaded=False)
    systems.clear()
    p25store.set_store(second)
    second.open()
    second.run_pending()
    assert second.state == "read_only"
    assert systems.get(*A).follows(1001) is False  # it reads what the first saved
    systems.user(A, lambda s: s.set_follow(1001, True))
    assert second.shutdown() == 1  # not saved, and said so
    db = sqlite3.connect(f"file:{tmp_path / p25store.FILE}?mode=ro", uri=True)
    assert db.execute("SELECT follow FROM talkgroups WHERE grp = 1001").fetchone() == (0,)
    db.close()
    systems._systems.update(tables)
    first.shutdown()


def test_changes_made_while_it_loads_are_refused(tmp_path):
    # nothing changes while the database loads; nothing is held for its end
    store = _open(tmp_path)
    systems.confirm(A, 1.0).heard(1001, 2.0, True, False, None)
    store.flush()
    store.run_pending()
    store.shutdown()
    systems.clear()
    store = p25store.P25Store(tmp_path, threaded=False)
    p25store.set_store(store)
    store.open()  # loading: nothing exists yet
    assert systems.confirm(A, 3.0) is None  # a device run anyway: its table comes at the load's end
    for op in (lambda s: s.set_follow(1001, False), lambda s: s.set_alias(1001, "late")):
        with pytest.raises(systems.DatabaseLoading):
            systems.user(A, op)
    with pytest.raises(systems.DatabaseLoading):
        systems.delete_system(A)
    store.run_pending()  # the load
    row = systems.get(*A).get(1001)
    assert row.follow is None and row.alias is None and row.calls == 1
    assert systems.get(*A).last_heard == 3.0
    systems.user(A, lambda s: s.set_alias(1001, "after"))
    store.run_pending()
    assert store.shutdown() == 0


def test_the_load_reads_every_row_across_pages(tmp_path, monkeypatch):
    """Keyset pages of 3 rows: every talkgroup, site and unit of two systems comes back, none twice; the units' pages
    span both systems, and units whose system has no row (before and after them) are skipped."""
    store = _open(tmp_path)
    b = (0xBEE00, 0x2A2)
    for key in (A, b):
        st = systems.confirm(key, 1.0)
        for g in range(1, 11):
            st.heard(g, 2.0, True, False, 0x1A5)
            st.unit_heard(100 + g, 2.0, group=g, transmission=True)
        for site in range(1, 5):
            st.heard_site(key[1], 1, site, None, False, 2.0)
        for u in (103, 109):
            systems.user(key, lambda s, u=u: s.set_unit_alias(u, f"Unit {u}"))
    store.flush()
    store.run_pending()
    store.shutdown()
    db = sqlite3.connect(tmp_path / p25store.FILE)
    for wacn, sysid, unit in ((0xBEE00, 0x2A0, 5), (0xBEE00, 0x2A0, 6), (0xBEE00, 0x2A3, 7)):
        db.execute(
            "INSERT INTO units (wacn, sysid, unit, transmissions, watch) VALUES (?, ?, ?, 0, 0)",
            (wacn, sysid, unit),
        )
    db.commit()
    db.close()
    monkeypatch.setattr(p25store, "PAGE_ROWS", 3)
    monkeypatch.setattr(p25store, "UNIT_PAGE_ROWS", 3)
    _open(tmp_path)
    for key in (A, b):
        st = systems.get(*key)
        assert st.groups() == list(range(1, 11)) and len(st.sites) == 4
        assert [u.unit for u in st.units()] == list(range(101, 111))
        assert {u.unit: u.alias for u in st.units() if u.alias} == {
            103: "Unit 103",
            109: "Unit 109",
        }
        assert all(u.last_group == u.unit - 100 and u.transmissions == 1 for u in st.units())


@pytest.mark.parametrize("name", ["cfg%2Dname", "cfg#tag", "cfg?x=1"])
def test_the_file_named_is_the_file_read_and_written(tmp_path, name):
    """A config directory whose name holds URI syntax: the store reads and writes its own file, not a sibling the name
    decodes to, and makes no other file."""
    sibling, mine = tmp_path / "cfg-name", tmp_path / name
    for d, alias in ((sibling, "Sibling"), (mine, "Mine")):
        d.mkdir()
        store = _open(d)
        systems.user(A, lambda s, a=alias: s.set_alias(1001, a))
        store.run_pending()
        store.shutdown()
    before = (sibling / p25store.FILE).read_bytes()
    store = _open(mine)
    assert store.state == "ready" and systems.get(*A).get(1001).alias == "Mine"
    systems.user(A, lambda s: s.set_follow(1001, False))
    store.run_pending()
    store.shutdown()
    db = sqlite3.connect(mine / p25store.FILE)
    assert db.execute("SELECT follow, alias FROM talkgroups").fetchall() == [(0, "Mine")]
    db.close()
    assert (sibling / p25store.FILE).read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["cfg-name", name])


@pytest.mark.parametrize(
    "commit_after", [("systems", 0), ("talkgroups", 1)], ids=["between-tables", "between-pages"]
)
def test_a_load_reads_one_committed_state(tmp_path, monkeypatch, commit_after):
    """A second tsdr (read-only) loading while the writer commits `none` gets one committed state, never the systems
    row of one and talkgroup rows of the other (a follow choice neither had)."""
    store = _open(tmp_path)
    for g in (1001, 1002, 1003):
        systems.user(A, lambda s, g=g: s.set_follow(g, g == 1002))
    store.run_pending()
    store.shutdown()
    path = tmp_path / p25store.FILE
    lock = os.open(tmp_path / f"{p25store.FILE}.lock", os.O_RDWR)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the writer holds it

    def none() -> None:
        db = sqlite3.connect(path, isolation_level=None)
        db.execute("BEGIN IMMEDIATE")
        row = systems.SystemRow(False, False, 0.0, 0.0, "")
        for sql, args in p25store._statements(systems.Write("all", A, (row,), True)):
            db.execute(sql, args)
        db.execute("COMMIT")
        db.close()

    pages = p25store.P25Store._pages

    def interleave(db, table, cols):
        for i, row in enumerate(pages(db, table, cols)):
            yield row
            if (table, i) == commit_after:
                none()

    monkeypatch.setattr(p25store, "PAGE_ROWS", 2)
    systems.clear()
    second = p25store.P25Store(tmp_path, threaded=False)
    p25store.set_store(second)
    second._pages = interleave
    second.open()
    second.run_pending()
    assert second.state == "read_only"
    st = systems.get(*A)
    # the state before the commit (on, 1001 and 1003 off): never on with the overrides cleared
    assert (st.follow_default, st.get(1001).follow, st.get(1003).follow) == (True, False, False)
    assert not st.follows(1001) and not st.follows(1003)
    second.shutdown()
    os.close(lock)


def test_a_change_committed_before_a_new_systems_first_flush_survives_a_kill(tmp_path):
    """The system's row goes to the file before any of its talkgroups', so a kill before the first flush keeps what was
    committed."""
    store = _open(tmp_path)
    systems.confirm(A, 1.0)  # a new system: its row not written yet
    systems.user(A, lambda s: s.set_alias(1001, "Fire"))
    store.run_pending()
    assert store.not_saved() == 0
    store._close_db()  # killed: no flush, no shutdown
    store._release()
    _open(tmp_path)
    row = systems.get(*A).get(1001)
    assert row is not None and row.alias == "Fire"


@pytest.mark.parametrize(
    "damage",
    [
        "UPDATE systems SET nacs = '154'",
        "UPDATE talkgroups SET keys = '132,7'",
        "UPDATE talkgroups SET nacs = '1a5,1000'",
        "UPDATE talkgroups SET calls = 'many'",
        "UPDATE sites SET cc_hz = 'x'",
        "UPDATE units SET transmissions = 'many'",
        # numbers too long to use (a time of 312+ digits overflows the float)
        "UPDATE talkgroups SET keys = '132,7,' || printf('%.400c', '9')",
        "UPDATE talkgroups SET nacs = '340,' || printf('%.400c', '9')",
        "UPDATE systems SET nacs = '340,' || printf('%.400c', '9')",
    ],
)
def test_a_malformed_value_fails_the_load_and_leaves_the_file(tmp_path, damage):
    """Values SQLite's own check passes but tsdr can't use (a flipped byte, a hand edit): the load fails (memory only,
    the file untouched) instead of the store's thread dying with P25 left loading."""
    store = _open(tmp_path)
    st = systems.confirm(A, 1.0)
    st.heard(1001, 2.0, True, True, 0x1A5)
    st.learn(1001, 0x84, 7, 3.0, True, None)
    st.heard_site(0x2A1, 1, 4, 858_487_500, False, 3.0)
    st.unit_heard(1000001, 2.0, group=1001, transmission=True)
    store.flush()
    store.run_pending()
    store.shutdown()
    path = tmp_path / p25store.FILE
    db = sqlite3.connect(path)
    db.execute(damage)
    db.commit()
    db.close()
    before = path.read_bytes()
    store = _open(tmp_path)
    assert store.state == "failed" and "damaged" in (store.reason or "")
    assert systems.ready() and systems.confirm(A, 5.0) is not None  # following works from memory
    systems.user(A, lambda s: s.set_follow(1001, False))
    assert store.shutdown() == 1
    assert path.read_bytes() == before


def test_an_error_on_the_stores_thread_fails_the_store(tmp_path, monkeypatch):
    """An unexpected error in a commit fails the store (counted, warned) instead of ending its thread."""
    systems.clear()
    store = p25store.P25Store(tmp_path)  # threaded, as the app makes it
    p25store.set_store(store)
    store.open()
    deadline = time.monotonic() + 5.0
    # the registry's tables published (the store says "ready" a moment before: a change then is refused)
    while not systems.ready() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert store.state == "ready"

    def broken(_write):
        raise TypeError("a bug")

    monkeypatch.setattr(p25store, "_statements", broken)
    systems.user(A, lambda s: s.set_follow(1001, False))
    while store.state == "ready" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert store.state == "failed" and store._thread is not None and store._thread.is_alive()
    assert store.shutdown() == 1


def test_an_exit_during_the_load_counts_nothing_unsaved(tmp_path):
    """A change during the load was refused, so an exit then has nothing unsaved (the count of changes held for the
    load's end is gone)."""
    _open(tmp_path).shutdown()
    systems.clear()
    store = p25store.P25Store(tmp_path, threaded=False)
    p25store.set_store(store)
    store.open()
    with pytest.raises(systems.DatabaseLoading):
        systems.user(A, lambda s: s.set_follow(1001, False))
    assert store.shutdown() == 0


def test_radioreference_export_parsing():
    raw = (
        "\ufeffDecimal,Hex,Alpha Tag,Mode,Description,Tag,Category,Priority\r\n"
        "514,202,AR EMS Disp,D,EMS Dispatch,EMS Dispatch,Armstrong Co EMS,1\r\n"
        "516,205,Wrong Hex,D,,,,\r\n"
        "0,0,Zero,D,,,,\r\n"
        "70000,11170,Too Big,D,,,,\r\n"
        "514,202,AR EMS Disp 2,DE,,EMS,Armstrong Co EMS,\r\n"
        "1851,73b,Café,Te,Fire,Fire Dispatch,Butler Co Fire,\r\n"
    ).encode()
    parsed = rr_import.parse(raw)
    assert parsed.fields == ("name", "description", "mode", "tag", "category")
    assert parsed.skipped == [3, 4, 5]
    assert parsed.repeated == [514]
    rows = {r["group"]: r for r in parsed.rows}
    assert rows["514"]["name"] == "AR EMS Disp 2" and rows["514"]["mode"] == "DE"
    assert rows["514"]["description"] is None  # an empty cell clears it
    assert rows["1851"]["name"] == "Café" and rows["1851"]["mode"] == "Te"
    latin = rr_import.parse("DEC\tAlpha Tag\n1851\tCaf\xe9\n".encode("latin-1"))
    assert latin.fields == ("name",) and latin.rows[0]["name"] == "Café"
    # a quoted newline stays one line; a cell past csv's limit (a binary file) is refused, not raised
    assert rr_import.parse(b'Decimal,Alpha Tag\n100,"Fire\nDisp"\n').rows[0]["name"] == "Fire Disp"
    with pytest.raises(rr_import.NotImportable):
        rr_import.parse(b'Decimal,Alpha Tag\n100,"' + b"x" * 200_000 + b'"\n')


def test_a_row_keeps_what_a_flush_found_against_a_later_op(tmp_path):
    """A flush's values are taken when it is queued; an op queued after it (a newer value) wins in the file."""
    store = _open(tmp_path)
    st = systems.confirm(A, 1.0)
    st.heard(1001, 2.0, True, False, None)
    store.flush()  # queued with calls 1, follow default
    systems.user(A, lambda s: s.set_follow(1001, False))  # queued after it
    store.run_pending()
    db = sqlite3.connect(f"file:{tmp_path / p25store.FILE}?mode=ro", uri=True)
    assert db.execute("SELECT follow, calls FROM talkgroups WHERE grp = 1001").fetchone() == (0, 1)
    db.close()
    store.shutdown()


def test_talkgroup_text_fields_parse():
    row = Talkgroup(1, keys="132,7,1500;128,0,2000", nacs="421,1000", has_key=True)
    assert row.key_list() == ((132, 7, 1.5), (128, 0, 2.0)) and row.nac_list() == ((421, 1.0),)
    assert row.latest_key == (132, 7)


# Schema version 1, as its files are: the starting point of the migration
_V1_SCHEMA = """
CREATE TABLE systems (wacn INTEGER NOT NULL, sysid INTEGER NOT NULL, follow_default INTEGER NOT NULL,
    follow_new INTEGER NOT NULL, first_heard INTEGER NOT NULL, last_heard INTEGER NOT NULL, nacs TEXT NOT NULL,
    PRIMARY KEY (wacn, sysid));
CREATE TABLE sites (wacn INTEGER NOT NULL, sysid INTEGER NOT NULL, site_sysid INTEGER NOT NULL, rfss INTEGER NOT NULL,
    site INTEGER NOT NULL, cc_hz INTEGER, adjacent INTEGER NOT NULL, first_heard INTEGER NOT NULL,
    last_heard INTEGER NOT NULL, PRIMARY KEY (wacn, sysid, site_sysid, rfss, site));
CREATE TABLE talkgroups (wacn INTEGER NOT NULL, sysid INTEGER NOT NULL, grp INTEGER NOT NULL, follow INTEGER,
    alias TEXT, name TEXT, description TEXT, mode TEXT, tag TEXT, category TEXT, first_heard INTEGER NOT NULL,
    last_heard INTEGER NOT NULL, calls INTEGER NOT NULL, seen_flagged INTEGER NOT NULL,
    seen_clear_flag INTEGER NOT NULL, seen_clear_voice INTEGER NOT NULL, flag_wrong INTEGER NOT NULL,
    keys TEXT NOT NULL, nacs TEXT NOT NULL, PRIMARY KEY (wacn, sysid, grp));
"""


def _rows(path) -> dict:
    db = sqlite3.connect(path)
    try:
        names = [
            r[0]
            for r in db.execute("SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name")
        ]
        return {n: sorted(db.execute(f"SELECT * FROM {n}").fetchall()) for n in names}
    finally:
        db.close()


def _v1_file(directory):
    """A version 1 file: its system following newly heard talkgroups not, TG 1001 off and named."""
    path = directory / p25store.FILE
    db = sqlite3.connect(path, isolation_level=None)
    db.executescript(f"BEGIN;{_V1_SCHEMA}PRAGMA user_version=1;COMMIT;")
    db.execute("INSERT INTO systems VALUES (?, ?, 1, 0, 1000, 2000, '')", A)
    db.execute(
        "INSERT INTO talkgroups VALUES (?, ?, 1001, 0, 'Fire', NULL, NULL, NULL, NULL, NULL, 1000, 2000, 3, 0, 0, 0,"
        " 0, '', '')",
        A,
    )
    db.close()
    return path


def test_a_version_1_file_is_migrated_after_a_backup(tmp_path):
    # Version 2: the priority and the units table, added in one transaction after a copy of the file as it was; the
    # file's rows kept; the priority then saved like any choice.
    path = _v1_file(tmp_path)
    before = _rows(path)

    store = _open(tmp_path)
    assert store.state == "ready"
    assert _rows(tmp_path / f"{p25store.FILE}.v1.bak") == before
    assert os.stat(tmp_path / f"{p25store.FILE}.v1.bak").st_mode & 0o777 == 0o600
    after = _rows(path)
    assert [r[:7] for r in after["systems"]] == before["systems"] and after["systems"][0][7] is None
    assert after["talkgroups"] == before["talkgroups"] and after["units"] == []
    state = systems.get(*A)
    assert state is not None and state.get(1001).alias == "Fire" and not state.follows(1001)
    assert not state.follow_new and state.priority is None

    systems.user(A, lambda s: s.set_priority(1001))  # its follow turned on
    store.run_pending()
    assert store.shutdown() == 0
    _open(tmp_path)
    again = systems.get(*A)
    assert again is not None and again.priority == 1001 and again.follows(1001)


@pytest.mark.skipif(os.geteuid() == 0, reason="a read-only directory doesn't stop root")
@pytest.mark.parametrize("lock_file", [False, True])
def test_a_whole_file_in_a_read_only_directory_is_read(tmp_path, lock_file):
    """A clean exit leaves no `-shm`, which SQLite must create to read a WAL file; in a read-only directory the file
    is read all the same (read-only, the user's choices in memory) and left as it is."""
    store = _open(tmp_path)
    st = systems.confirm(A, 1.0)
    st.heard(1001, 2.0, True, True, 0x1A5)
    systems.user(A, lambda s: s.set_follow(1001, False))
    systems.user(A, lambda s: s.set_alias(1001, "x"))
    store.flush()
    store.run_pending()
    assert store.shutdown() == 0
    path = tmp_path / p25store.FILE
    assert not path.with_name(path.name + "-shm").exists()
    lock = tmp_path / f"{p25store.FILE}.lock"
    if not lock_file:
        lock.unlink(missing_ok=True)
    before = path.read_bytes()
    tmp_path.chmod(0o555)
    try:
        store = _open(tmp_path)
        assert store.state == "read_only"
        row = systems.get(*A).get(1001)
        assert row is not None and row.follow is False and row.alias == "x"
        store.shutdown()
    finally:
        tmp_path.chmod(0o755)
    assert path.read_bytes() == before


def test_a_file_read_whole_stays_in_memory_when_it_cant_be_written(tmp_path, monkeypatch):
    # the migration's backup failing (a full disk) discarded the tables read, so every choice and name was lost for
    # the session; the file is read whole: it stays in memory, read-only, the file as it was.
    path = _v1_file(tmp_path)
    before = path.read_bytes()

    def full(store, db, version):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(p25store.P25Store, "_backup", full)
    store = _open(tmp_path)
    assert store.state == "read_only"
    state = systems.get(*A)
    assert state is not None and state.get(1001).alias == "Fire" and not state.follows(1001)
    assert path.read_bytes() == before


def _locked_after_the_read(monkeypatch, path, holders):
    """Another program taking the file's lock (SQLite's exclusive locking mode, nothing changed) after the store's whole
    read, before its backup; its connection kept in `holders`."""
    read = p25store.P25Store._read_file

    def read_then_lock(store, *args, **kwargs):
        result = read(store, *args, **kwargs)
        db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("BEGIN EXCLUSIVE")
        db.execute("COMMIT")
        holders.append(db)
        return result

    monkeypatch.setattr(p25store.P25Store, "_read_file", read_then_lock)


@pytest.mark.parametrize("released", [False, True])
def test_a_lock_at_the_migrations_backup_is_waited_on_for_the_busy_timeout(
    tmp_path, monkeypatch, released
):
    # SQLite's backup API retries a lock without limit, so another program holding the file's lock kept a file read
    # whole from being published (P25 followed nothing). The backup waits BUSY_TIMEOUT_S, then the file is used
    # read-only with its tables; a lock released sooner lets the migration go on.
    path = _v1_file(tmp_path)
    before = path.read_bytes()
    holders: list[sqlite3.Connection] = []
    _locked_after_the_read(monkeypatch, path, holders)
    monkeypatch.setattr(p25store, "BUSY_TIMEOUT_S", 5.0 if released else 0.3)
    store = p25store.P25Store(tmp_path)
    p25store.set_store(store)
    try:
        store.open()
        end = time.monotonic() + 10
        while not systems.ready() and time.monotonic() < end:  # the tables published
            if released and holders:
                time.sleep(0.3)  # into the backup's wait
                holders.pop().close()
            time.sleep(0.01)
        state = systems.get(*A)
        assert state is not None and state.get(1001).alias == "Fire" and not state.follows(1001)
        if released:
            assert store.state == "ready" and (tmp_path / f"{p25store.FILE}.v1.bak").exists()
        else:
            assert store.state == "read_only" and "locked" in str(store.reason)
            assert not (tmp_path / f"{p25store.FILE}.v1.bak").exists()
    finally:
        for db in holders:
            db.close()
        store.shutdown()
    if not released:
        assert path.read_bytes() == before


def test_an_exit_during_the_backups_wait_ends_it(tmp_path, monkeypatch):
    # an exit while the backup waited for another program's lock outlived the exit's wait: a partial copy left as the
    # backup, the writer's lock held to the end of the process.
    path = _v1_file(tmp_path)
    before = path.read_bytes()
    holders: list[sqlite3.Connection] = []
    _locked_after_the_read(monkeypatch, path, holders)
    monkeypatch.setattr(p25store, "BUSY_TIMEOUT_S", 60.0)
    waiting = threading.Event()
    backup = p25store.P25Store._backup

    def flagged(store, db, version):
        waiting.set()
        return backup(store, db, version)

    monkeypatch.setattr(p25store.P25Store, "_backup", flagged)
    store = p25store.P25Store(tmp_path)
    p25store.set_store(store)
    try:
        store.open()
        assert waiting.wait(10)
        time.sleep(0.2)  # into the backup's wait
        t0 = time.monotonic()
        store.shutdown()
        assert time.monotonic() - t0 < p25store.EXIT_WAIT_S
        assert store._thread is not None and not store._thread.is_alive()
        assert not (tmp_path / f"{p25store.FILE}.v1.bak").exists()
        fd = os.open(tmp_path / f"{p25store.FILE}.lock", os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the writer's lock released
        finally:
            os.close(fd)
    finally:
        for db in holders:
            db.close()
    assert path.read_bytes() == before


def test_the_priority_talkgroups_row_is_saved_with_the_priority(tmp_path):
    # a talkgroup heard (its row in memory, not yet flushed) made the priority: the file held the priority and not the
    # row, so after a kill the priority talkgroup followed the setting for newly heard ones: off.
    store = _open(tmp_path)
    st = systems.confirm(A, 1_760_000_000.0)
    st.heard(1001, 1_760_000_001.0, True, False, 0x1A5)
    systems.user(A, lambda s: s.set_follow_new(False))
    systems.user(A, lambda s: s.set_priority(1001))
    store.run_pending()
    store._close_db()  # a kill: no flush, no shutdown
    store._release()
    _open(tmp_path)
    again = systems.get(*A)
    assert again is not None and again.priority == 1001 and again.follows(1001)


_SITES_HEADER = b"wacn,sysid,rfss,site,nac,name,county,control_channels_mhz,voice_channels_mhz"


def test_a_sites_csv_is_read_or_refused_whole():
    # the header tells it from a talkgroup export; blank NAC, name, county and voice channels taken (the real
    # PA-STARNet page has them); a bad row refuses the whole file, naming its line
    text = (
        _SITES_HEADER
        + b",bands,system_name\n"
        + (
            b"BEE00,942,1,1,942,Garland,Warren,154.2575,152.0825;155.1375,VHF,PA-STARNet\n"
            b"BEE00,942,1,130,,PSP Lehighton,,152.125,,VHF,\n"
            b"BEE00,152,1,2,152,Westmoreland East,Westmoreland,858.4375,851.8625,800,ICORRS\n"
        )
    )
    assert sites_import.is_sites(text) and not sites_import.is_sites(
        b"Decimal,Hex,Alpha Tag\n1,1,A\n"
    )
    parsed = sites_import.parse(text)
    pa, ic = parsed[(0xBEE00, 0x942)], parsed[(0xBEE00, 0x152)]
    assert pa.name == "PA-STARNet" and ic.name == "ICORRS"
    assert pa.sites[(0x942, 1, 1)] == (
        "Garland",
        "Warren",
        0x942,
        (154_257_500,),
        (152_082_500, 155_137_500),
    )
    assert pa.sites[(0x942, 1, 130)] == ("PSP Lehighton", None, None, (152_125_000,), ())
    for row, why in [
        (b"BEE00,942,1,2,XYZ,a,b,154.2575,", "line 3: NAC 'XYZ'"),
        (b"BEE00,942,1,2,942,a,b,,154.2575", "line 3: no control channel"),
        (b"BEE00,942,1,2,942,a,b,2400.0,", "line 3: control channel 2400.0 MHz is outside"),
        (b"BEE00,942,1,2,942,a,b,154.2575,46.5", "line 3: voice channel 46.5 MHz is outside P25's"),
        (b"BEE00,942,1,256,942,a,b,154.2575,", "line 3: site '256'"),
        (b"BEE00,942,1,1,942,a,b,154.2575,", "line 3: site 1-1 of BEE00-942 is on line 2 too"),
    ]:
        with pytest.raises(sites_import.NotImportable, match=why):
            sites_import.parse(_SITES_HEADER + b"\nBEE00,942,1,1,942,a,b,154.2575,\n" + row + b"\n")
    # a sites CSV short of a column (its own columns there) is refused naming it
    short = _SITES_HEADER.replace(b",county", b"") + b"\nBEE00,942,1,1,942,a,154.2575,\n"
    assert sites_import.is_sites(short)
    with pytest.raises(sites_import.NotImportable, match="no county column"):
        sites_import.parse(short)
    with pytest.raises(sites_import.NotImportable, match="named two ways"):
        sites_import.parse(
            _SITES_HEADER
            + b",system_name\nBEE00,942,1,1,942,a,b,154.2575,,A\nBEE00,942,1,2,942,a,b,154.2575,,B\n"
        )


def test_a_reimport_replaces_the_imported_fields_and_keeps_the_heard(tmp_path):
    # hearing never writes an imported field, an import never a heard one; a re-import leaves none of the system's
    # old imported fields: a site it lacks loses them, and its row when nothing heard remains; an imported NAC
    # names the system before any is heard; all of it saved
    store = _open(tmp_path)
    st = systems.confirm(A, 1_760_000_000.0)

    def imp(rows: bytes, name: bytes = b""):
        given = sites_import.parse(
            _SITES_HEADER + b",system_name\n" + rows.replace(b"\n", b"," + name + b"\n")
        )
        return systems.user(A, lambda s: s.import_sites(given[A].sites, given[A].name))

    assert imp(b"BEE00,2A1,1,1,1A5,One,,858.4875,\nBEE00,2A1,1,2,1A6,Two,,859.0125,\n", b"Sys") == (
        2,
        0,
        0,
    )
    # one import, one transaction: a kill can't leave part of it in the file
    assert [[w.kind for w in item.writes] for item in store._pending] == [["site_import"]]
    assert st.uses_nac(0x1A6) and not st.uses_nac(0x1A7) and st.name == "Sys"
    st.heard_site(
        0x2A1, 1, 2, 859_012_500, True, 1_760_000_001.0
    )  # imported only: the heard fields set
    st.heard_site(0x2A1, 1, 3, 860_000_000, False, 1_760_000_002.0)
    two = st.sites[(0x2A1, 1, 2)]
    assert two.heard and two.adjacent and two.first_heard == 1_760_000_001.0 and two.name == "Two"
    # the re-import: 1-1 gone (never heard), 1-2 loses its imported fields (heard), 1-3 gets them, 1-4 new
    assert imp(b"BEE00,2A1,1,3,1A7,Three,,860.0,\nBEE00,2A1,1,4,,Four,,861.0,\n") == (1, 1, 2)
    assert set(st.sites) == {(0x2A1, 1, 2), (0x2A1, 1, 3), (0x2A1, 1, 4)} and st.name is None
    assert st.sites[(0x2A1, 1, 2)] == two._replace(name=None, nac=None, control=())
    three = st.sites[(0x2A1, 1, 3)]
    assert (
        three[3:7] == (860_000_000, False, 1_760_000_002.0, 1_760_000_002.0)
        and three.name == "Three"
    )
    assert not st.uses_nac(0x1A5) and not st.uses_nac(0x1A6) and st.uses_nac(0x1A7)
    store.flush()
    store.run_pending()
    sites = dict(st.sites)
    assert store.shutdown() == 0
    _open(tmp_path)
    again = systems.get(*A)
    assert (
        again is not None and again.sites == sites and again.name is None and again.uses_nac(0x1A7)
    )


def test_a_version_2_file_is_migrated_after_a_backup(tmp_path):
    # Version 3: the sites' imported columns and the systems' name added in one transaction after a copy of the file
    # as it was; its rows kept, a heard site's imported fields empty
    path = tmp_path / p25store.FILE
    db = sqlite3.connect(path, isolation_level=None)
    db.executescript(
        f"BEGIN;{_V1_SCHEMA}ALTER TABLE systems ADD COLUMN priority INTEGER;CREATE TABLE units (wacn INTEGER NOT NULL,"
        " sysid INTEGER NOT NULL, unit INTEGER NOT NULL, first_seen INTEGER, last_seen INTEGER, transmissions INTEGER"
        " NOT NULL, last_group INTEGER, last_aff_group INTEGER, last_rfss INTEGER, last_site INTEGER, alias TEXT,"
        " watch INTEGER NOT NULL, PRIMARY KEY (wacn, sysid, unit));PRAGMA user_version=2;COMMIT;"
    )
    db.execute("INSERT INTO systems VALUES (?, ?, 1, 1, 1000, 2000, '421,2000', 1001)", A)
    db.execute("INSERT INTO sites VALUES (?, ?, 673, 1, 4, 858487500, 0, 1000, 2000)", A)
    db.close()
    before = _rows(path)

    store = _open(tmp_path)
    assert store.state == "ready"
    assert _rows(tmp_path / f"{p25store.FILE}.v2.bak") == before
    after = _rows(path)
    assert [r[:8] for r in after["systems"]] == before["systems"] and after["systems"][0][8] is None
    assert after["sites"] == [(*before["sites"][0], None, None, None, "", "")]
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == p25store.SCHEMA_VERSION == 3
    state = systems.get(*A)
    assert state is not None and state.priority == 1001 and state.uses_nac(421)
    site = state.sites[(673, 1, 4)]
    assert site.heard and not site.imported and site.cc_hz == 858_487_500


def test_deleting_a_system_removes_all_of_it_in_one_transaction(tmp_path):
    # its sites, talkgroups, units, priority and row go, from memory at once and from the file in one transaction
    # (children first: no child row without its system's); another system stays; heard again it starts afresh with the
    # defaults
    store = _open(tmp_path)
    other = (0xBEE01, 0x2A1)
    for key in (A, other):
        st = systems.confirm(key, 1_760_000_000.0)
        st.heard(1001, 1_760_000_001.0, True, False, 0x1A5)
        st.unit_heard(1000001, 1_760_000_002.0, group=1001)
        st.heard_site(key[1], 1, 4, 858_487_500, False, 1_760_000_003.0)
        systems.user(key, lambda s: s.set_priority(1001))
        systems.user(key, lambda s: s.set_follow_new(False))
    store.flush()
    store.run_pending()
    # a table another thread holds across the deletion (the decoder's mid-message, a flush's list of tables): nothing
    # of it written after the deletion
    held = systems.get(*A)
    assert systems.delete_system(A) == (1, 1, 1)
    assert held is not None
    held.heard(1002, 1_760_000_004.0, True, False, 0x1A5)
    held.unit_heard(1000002, 1_760_000_004.0, group=1002)
    held.flush()
    assert systems.get(*A) is None and systems.get(*other) is not None
    # a change aimed at the system heard takes it for none until it is confirmed again
    assert systems.deleted(A) and not systems.deleted(other)
    assert [[w.kind for w in item.writes] for item in store._pending] == [["system_delete"]]
    store.run_pending()
    with sqlite3.connect(tmp_path / p25store.FILE) as db:
        for table in ("systems", "sites", "talkgroups", "units"):
            keys = {r[:2] for r in db.execute(f"SELECT wacn, sysid FROM {table}")}
            assert keys == {other}, table
    again = systems.confirm(A, 1_760_000_010.0)
    assert again is not None and again.follow_new and again.priority is None and not again.rows()
    assert not systems.deleted(A)
    # no such system: nothing to delete
    assert systems.delete_system((0xBEE09, 0x111)) is None


def test_a_deleted_site_returns_as_heard(tmp_path):
    # Del of a site removes its row, heard or imported; heard again it returns as heard only
    store = _open(tmp_path)
    st = systems.confirm(A, 1_760_000_000.0)
    given = sites_import.parse(_SITES_HEADER + b"\nBEE00,2A1,1,4,1A5,North,,858.4875,\n")[A]
    systems.user(A, lambda s: s.import_sites(given.sites, given.name))
    st.heard_site(0x2A1, 1, 4, 858_487_500, False, 1_760_000_001.0)
    deleted = systems.user(A, lambda s: s.delete_sites([(0x2A1, 1, 4), (0x2A1, 9, 9)]))
    assert deleted == [(0x2A1, 1, 4)]
    assert not st.sites and not st.uses_nac(0x1A5)
    store.run_pending()
    with sqlite3.connect(tmp_path / p25store.FILE) as db:
        assert db.execute("SELECT count(*) FROM sites").fetchone()[0] == 0
    st.heard_site(0x2A1, 1, 4, 858_487_500, False, 1_760_000_002.0)
    site = st.sites[(0x2A1, 1, 4)]
    assert site.heard and not site.imported


def test_a_deleted_system_is_made_again_only_by_its_confirmation_or_an_import(tmp_path):
    # after a deletion an ordinary change is refused where it is applied; an import naming the system makes it
    # again (`makes`); the system's confirmation too. While the store loads, a deletion is refused
    store = _open(tmp_path)
    st = systems.confirm(A, 1_760_000_000.0)
    st.heard(1001, 1_760_000_001.0, True, False, 0x1A5)
    store.flush()
    store.run_pending()
    assert systems.delete_system(A) == (0, 1, 0)
    with pytest.raises(systems.SystemDeleted):
        systems.user(A, lambda s: s.set_alias(1001, "live"))
    given = sites_import.parse(_SITES_HEADER + b"\nBEE00,2A1,1,4,1A5,North,,858.4875,\n")[A]
    systems.user(A, lambda s: s.import_sites(given.sites, given.name), makes=True)
    assert systems.get(*A) is not None and not systems.deleted(A)
    systems.user(A, lambda s: s.set_alias(1001, "after the import"))
    assert systems.get(*A).get(1001).alias == "after the import"
    systems.delete_system(A)
    assert systems.confirm(A, 1_760_000_002.0) is not None and not systems.deleted(
        A
    )  # its confirmation makes it again
    store.run_pending()
    assert store.shutdown() == 0
    systems.clear()
    store = p25store.P25Store(tmp_path, threaded=False)
    p25store.set_store(store)
    store.open()
    with pytest.raises(systems.DatabaseLoading):
        systems.delete_system(A)
    store.run_pending()
    assert systems.get(*A) is not None


def test_on_windows_the_store_imports_and_the_database_is_not_used(tmp_path, monkeypatch):
    """Windows has no fcntl, whose flock is the writer's lock: the module still imports (tsdr starts), and the database
    isn't used, P25 keeping everything in memory as with --no-p25-db."""
    monkeypatch.setattr(sys, "platform", "win32")
    # `import fcntl` raises ImportError, as on Windows
    monkeypatch.setitem(sys.modules, "fcntl", None)
    # the real module back afterwards, for the tests after this one
    monkeypatch.setattr(p25_package, "store", p25store)
    monkeypatch.delitem(sys.modules, "tsdr.radio.decoders.p25.store")
    windows = importlib.import_module("tsdr.radio.decoders.p25.store")
    assert windows.enable(tmp_path) is None and windows.get() is None
    assert not (tmp_path / p25store.FILE).exists()
