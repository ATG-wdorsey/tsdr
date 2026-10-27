"""The P25 activity log: a CSV row per call closed while it is on, the header once, the file private, made again when
deleted; a write that fails puts it in ERROR, the rows after it counted as lost; a cell a spreadsheet would read as a
formula is written as text; unit IDs masked under TSDR_REDACT_UNIT_IDS=1."""

import csv
import errno
import os
import threading

import pytest

from tsdr.radio.decoders.p25 import activity_log, systems
from tsdr.radio.decoders.p25.decoder import P25LogEntry

A = (0xBEE00, 0x2A1)


@pytest.fixture
def log():
    systems.clear()
    out = activity_log.ActivityLog()
    yield out
    out.shutdown()
    systems.clear()


def _entry(group: int, start: float = 1_760_000_000.0) -> P25LogEntry:
    return P25LogEntry(
        start, start + 2.5, group, 851_012_500, 0x80, "played", 9, None, None, A, 1, 0x1A5
    )


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def test_a_row_per_call_the_header_once_and_the_file_made_again(tmp_path, log):
    st = systems.system_for(*A)
    st.set_alias(1001, "=SUM(A1)")
    st.set_unit_alias(1000001, "Engine 5")
    path = tmp_path / "calls.csv"
    log.start(path)
    log.row("rtl0", _entry(1001), (1000001, 1000002))
    log.row("rtl0", _entry(2002), ())
    assert log.drain()
    rows = _rows(path)
    assert rows[0] == list(activity_log.HEADER) and len(rows) == 3
    first = dict(zip(rows[0], rows[1], strict=True))
    assert (
        first["radio"] == "rtl0" and first["talkgroup"] == "1001" and first["name"] == "'=SUM(A1)"
    )
    assert (first["wacn"], first["sysid"], first["nac"], first["emergency"]) == (
        "BEE00",
        "2A1",
        "1A5",
        "yes",
    )
    assert first["talkers"] == "1000001 (Engine 5); 1000002"
    assert path.stat().st_mode & 0o777 == 0o600
    path.unlink()  # deleted while on: made again, with its header
    log.row("rtl0", _entry(3003), ())
    assert log.stop() == f"P25 activity log off ({path})"
    rows = _rows(path)
    assert rows[0] == list(activity_log.HEADER) and [r[6] for r in rows[1:]] == ["3003"]
    log.row("rtl0", _entry(4004), ())  # off: nothing
    assert log.drain() and len(_rows(path)) == 2


def test_a_failed_write_is_an_error_and_the_rows_after_it_are_lost(tmp_path, log, monkeypatch):
    path = tmp_path / "calls.csv"
    log.start(path)

    class FullDisk:
        """The module's `os`, its `open` failing (a full disk)."""

        def __getattr__(self, name):
            return getattr(os, name)

        def open(self, *args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(activity_log, "os", FullDisk())
    log.row("rtl0", _entry(1001), ())
    assert log.drain()
    assert log.state == "error" and "No space left" in (log.notice() or "")
    assert log.notice() is None  # warned once
    monkeypatch.setattr(activity_log, "os", os)
    log.row("rtl0", _entry(2002), ())  # in ERROR: counted, not written
    assert log.stop().endswith("2 rows lost: No space left on device)")
    assert not path.exists()


def test_a_path_it_cant_use_is_refused(tmp_path, log):
    with pytest.raises(ValueError, match="no directory"):
        log.start(tmp_path / "missing" / "calls.csv")
    with pytest.raises(ValueError, match="is a directory"):
        log.start(tmp_path)
    assert log.state == "off"


def test_unit_ids_are_masked_under_the_switch(tmp_path, log, monkeypatch):
    monkeypatch.setenv("TSDR_REDACT_UNIT_IDS", "1")
    systems.system_for(*A).set_unit_alias(1000001, "Engine 5")
    path = tmp_path / "calls.csv"
    log.start(path)
    log.row("rtl0", _entry(1001), (1000001,))
    log.stop()
    text = path.read_text()
    assert "1000001" not in text and "Engine" not in text and "<unit> (<unit>)" in text


def test_a_write_cut_short_leaves_no_torn_row_and_is_counted(tmp_path, log, monkeypatch):
    # a disk with room for part of a row wrote that part and said nothing: the row lost uncounted, the next one glued
    # to it. The part is taken back and the write is an error (ERROR, the row counted, warned once).
    path = tmp_path / "calls.csv"
    log.start(path)
    log.row("rtl0", _entry(1001), ())
    assert log.drain()
    whole = path.read_bytes()

    class AlmostFull:
        """The module's `os`, its `write` landing 20 bytes (a nearly full disk)."""

        def __getattr__(self, name):
            return getattr(os, name)

        def write(self, fd, data):
            return os.write(fd, data[:20])

    monkeypatch.setattr(activity_log, "os", AlmostFull())
    log.row("rtl0", _entry(2002), ())
    assert log.drain()
    assert log.state == "error" and log.lost == 1 and "No space left" in (log.notice() or "")
    assert path.read_bytes() == whole
    monkeypatch.setattr(activity_log, "os", os)
    log.stop()
    log.start(path)  # space again: the rows after it are whole
    log.row("rtl0", _entry(3003), ())
    log.stop()
    rows = _rows(path)
    assert [r[6] for r in rows[1:]] == ["1001", "3003"] and all(
        len(r) == len(activity_log.HEADER) for r in rows
    )


def test_a_fifo_is_refused_and_never_holds_up_the_exit(tmp_path, log):
    # a FIFO as the log file was accepted; once its reader had gone the writer waited in `open` for good, and the exit
    # waited on the writer: tsdr never ended.
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        log.start(fifo)
    path = tmp_path / "calls.csv"
    log.start(path)
    os.mkfifo(path)  # made in the file's place after `p25 log` (before its first row)
    log.row("rtl0", _entry(1001), ())
    done = threading.Event()
    threading.Thread(target=lambda: (log.shutdown(1.0), done.set()), daemon=True).start()
    assert done.wait(5)
    assert log.state == "error" and log.lost == 1


def test_a_row_it_cant_encode_is_an_error_and_the_writer_lives_on(tmp_path, log, monkeypatch):
    # an exception other than OSError ended the listener's thread: the log stayed ON, the rows after it lost
    # uncounted, every drain waiting its full budget.
    path = tmp_path / "calls.csv"
    log.start(path)
    monkeypatch.setattr(
        activity_log, "_row", lambda radio, e, talkers: ("x\udc80",) * len(activity_log.HEADER)
    )
    log.row("rtl0", _entry(1001), ())
    assert log.drain(1.0)
    assert log.state == "error" and log.lost == 1
    log.row("rtl0", _entry(2002), ())
    assert log.drain(1.0) and log.lost == 2


def test_a_row_for_the_file_before_a_switch_that_fails_is_counted_and_said(
    tmp_path, log, monkeypatch
):
    # a row queued for the old file before `p25 log <new>`, its write failing after the switch, was dropped: not
    # counted, warned or reported. It is counted as the earlier file's, said once and by `off`; the new file works.
    old, new = tmp_path / "old.csv", tmp_path / "new.csv"
    gate = threading.Event()
    write = log._write

    def held(path, row):
        gate.wait(5)  # the listener reaches the old row only after the switch
        write(path, row)

    class OldFull:
        """The module's `os`, the old file's `open` failing (its disk full)."""

        def __getattr__(self, name):
            return getattr(os, name)

        def open(self, path, *args, **kwargs):
            if str(path) == str(old):
                raise OSError(errno.ENOSPC, "No space left on device")
            return os.open(path, *args, **kwargs)

    monkeypatch.setattr(log, "_write", held)
    monkeypatch.setattr(activity_log, "os", OldFull())
    log.start(old)
    log.row("rtl0", _entry(1001), ())
    log.start(new)
    log.row("rtl0", _entry(2002), ())
    gate.set()
    assert log.drain()
    assert log.state == "on" and log.lost_earlier == 1
    assert "old.csv" in (log.notice() or "") and log.notice() is None
    assert "1 row for" in log.describe()
    assert log.stop().endswith(f"1 row for {old} lost (No space left on device)")
    assert [r[6] for r in _rows(new)[1:]] == ["2002"]


def test_it_writes_without_o_nonblock_as_on_windows(tmp_path, log, monkeypatch):
    """Windows has no O_NONBLOCK: the file is still opened and written."""
    monkeypatch.delattr(os, "O_NONBLOCK")
    path = tmp_path / "calls.csv"
    log.start(path)
    log.row("rtl0", _entry(1001), ())
    assert log.drain()
    assert log.state == "on" and [r[6] for r in _rows(path)[1:]] == ["1001"]
