"""The P25 database (DESIGN-M4b section 6): what it saves comes back after a restart, every column of every table; a
deleted talkgroup stays deleted; a file it can't read is left as it is; a second tsdr on the same file only reads it;
the user's changes made while it loads are applied in order; the RadioReference import's parsing."""

import fcntl
import os
import sqlite3
import time

import pytest

from tsdr.radio.decoders.p25 import rr_import, systems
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
    st.heard(1001, 1_760_000_001.125, True, True, 0x1A5)  # a fractional time (R49-3)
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
    store.flush()
    store.run_pending()
    before = {r.group: r for r in st.rows()}
    sites = dict(st.sites)
    nacs = dict(st.nacs)
    assert store.shutdown() == 0

    _open(tmp_path)
    again = systems.get(*A)
    assert again is not None
    assert {r.group: r for r in again.rows()} == before
    assert again.sites == sites and again.nacs == nacs
    assert (again.follow_default, again.follow_new) == (True, False)
    row = again.get(1001)
    assert row.follow is False and row.alias == "Fire Dispatch" and row.flag_wrong and row.has_key
    assert [k[:2] for k in row.key_list()] == [(0x84, 7), (0x80, 0)]
    assert row.key_list()[0][2] == 1_760_000_003.75
    assert again.get(1002).mode == "De" and again.get(1002).name == "EMS"
    assert again.groups_on(0x293) == [1001]


def test_delete_stays_deleted_and_heard_again_starts_afresh(tmp_path):
    store = _open(tmp_path)
    st = systems.confirm(A, 1.0)
    st.heard(1001, 2.0, True, True, 0x1A5)
    st.learn(1001, 0x84, 7, 3.0, True, None)
    systems.user(A, lambda s: s.set_alias(1001, "x"))
    store.flush()
    store.run_pending()
    systems.user(A, lambda s: s.delete([1001]))
    st.heard(1001, 4.0, True, None, None)  # heard again after the delete: a new row
    store.flush()
    store.run_pending()
    store.shutdown()
    _open(tmp_path)
    row = systems.get(*A).get(1001)
    assert row is not None and row.alias is None and row.keys == "" and row.first_heard == 4.0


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


def test_changes_made_while_it_loads_are_applied_in_order(tmp_path):
    store = _open(tmp_path)
    systems.confirm(A, 1.0).heard(1001, 2.0, True, False, None)
    store.flush()
    store.run_pending()
    store.shutdown()
    systems.clear()
    store = p25store.P25Store(tmp_path, threaded=False)
    p25store.set_store(store)
    store.open()  # loading: nothing exists yet
    assert systems.confirm(A, 3.0) is None
    applied, _ = systems.user(A, lambda s: s.set_follow(1001, False))
    assert not applied
    systems.user(A, lambda s: s.set_follow(1001, True))
    systems.user(A, lambda s: s.set_alias(1001, "late"))
    store.run_pending()  # the load, then the held changes, in order
    row = systems.get(*A).get(1001)
    assert row.follow is True and row.alias == "late" and row.calls == 1
    store.run_pending()
    assert store.shutdown() == 0


def test_the_load_reads_every_row_across_pages(tmp_path, monkeypatch):
    """Keyset pages (R49-1) of 3 rows: every talkgroup and site of two systems comes back, none twice."""
    store = _open(tmp_path)
    b = (0xBEE00, 0x2A2)
    for key in (A, b):
        st = systems.confirm(key, 1.0)
        for g in range(1, 11):
            st.heard(g, 2.0, True, False, 0x1A5)
        for site in range(1, 5):
            st.heard_site(key[1], 1, site, None, False, 2.0)
    store.flush()
    store.run_pending()
    store.shutdown()
    monkeypatch.setattr(p25store, "PAGE_ROWS", 3)
    _open(tmp_path)
    for key in (A, b):
        st = systems.get(*key)
        assert st.groups() == list(range(1, 11)) and len(st.sites) == 4


@pytest.mark.parametrize("name", ["cfg%2Dname", "cfg#tag", "cfg?x=1"])
def test_the_file_named_is_the_file_read_and_written(tmp_path, name):
    """R63-1: a config directory whose name holds URI syntax: the store reads and writes its own file, not a sibling the
    name decodes to, and makes no other file."""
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
    """R63-2: a second tsdr (read-only) loading while the writer commits `none` gets one committed state, never the
    systems row of one and talkgroup rows of the other (a follow choice neither had)."""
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

    def interleave(db, table):
        for i, row in enumerate(pages(db, table)):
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
    """R58-1: the system's row goes to the file before any of its talkgroups' (I29), so a kill before the first flush
    keeps what was committed."""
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
        # numbers too long to use (R62-1: a time of 312+ digits overflows the float)
        "UPDATE talkgroups SET keys = '132,7,' || printf('%.400c', '9')",
        "UPDATE talkgroups SET nacs = '340,' || printf('%.400c', '9')",
        "UPDATE systems SET nacs = '340,' || printf('%.400c', '9')",
    ],
)
def test_a_malformed_value_fails_the_load_and_leaves_the_file(tmp_path, damage):
    """R58-2: values SQLite's own check passes but tsdr can't use (a flipped byte, a hand edit): the load fails (memory
    only, the file untouched) instead of the store's thread dying with P25 left loading."""
    store = _open(tmp_path)
    st = systems.confirm(A, 1.0)
    st.heard(1001, 2.0, True, True, 0x1A5)
    st.learn(1001, 0x84, 7, 3.0, True, None)
    st.heard_site(0x2A1, 1, 4, 858_487_500, False, 3.0)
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
    """R58-2: an unexpected error in a commit fails the store (counted, warned) instead of ending its thread."""
    systems.clear()
    store = p25store.P25Store(tmp_path)  # threaded, as the app makes it
    p25store.set_store(store)
    store.open()
    deadline = time.monotonic() + 5.0
    while store.state == "loading" and time.monotonic() < deadline:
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


def test_an_exit_during_the_load_counts_the_held_changes_once(tmp_path):
    """R58-4: the load finishing during the exit's wait publishes nothing held."""
    _open(tmp_path).shutdown()
    systems.clear()
    store = p25store.P25Store(tmp_path, threaded=False)
    p25store.set_store(store)
    store.open()
    systems.user(A, lambda s: s.set_follow(1001, False))  # held
    assert store.shutdown() == 1  # the load runs in it (no thread), after it was abandoned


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
    # a quoted newline stays one line (R58-6); a cell past csv's limit (a binary file) is refused, not raised (R58-2)
    assert rr_import.parse(b'Decimal,Alpha Tag\n100,"Fire\nDisp"\n').rows[0]["name"] == "Fire Disp"
    with pytest.raises(rr_import.NotImportable):
        rr_import.parse(b'Decimal,Alpha Tag\n100,"' + b"x" * 200_000 + b'"\n')


def test_a_row_keeps_what_a_flush_found_against_a_later_op(tmp_path):
    """6.3: a flush's values are taken when it is queued; an op queued after it (a newer value) wins in the file."""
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
