"""The P25 activity log: one CSV row per call as it closes into a decoder's call log, in a file the user names
(`p25 log <file>`, `p25 log off`). tsdr never reads it back.

- **Its own writer, independent of the store:** a logger of its own whose `QueueHandler` only enqueues (the pipeline
  threads never wait on the file), and a `QueueListener` thread writing the rows. Each row carries its file, so rows
  queued before a switch go to the old file. The file is opened per row with `O_APPEND` (mode 0600), so a file deleted
  or moved is created again, with a header, as is an empty one.
- **States:** OFF, ON, ERROR (a write failed: warned once in the log and on the status line; later rows counted as
  lost until `p25 log off` or a new file).
- **One file for every radio:** the `radio` column names the device.
- **Text cells** beginning with `=`, `+`, `-` or `@` get a `'` in front (a spreadsheet would read a formula).
- **Unit IDs and aliases** through `format_unit` (`<unit>` under `TSDR_REDACT_UNIT_IDS=1`).
"""

from __future__ import annotations

import atexit
import csv
import errno
import io
import logging
import logging.handlers
import os
import queue
import stat
import threading
import time
from pathlib import Path

from tsdr.radio.decoders.p25 import systems
from tsdr.radio.decoders.p25.units import format_alias, format_unit

logger = logging.getLogger(__name__)

HEADER = ("radio", "start", "duration_s", "wacn", "sysid", "nac", "talkgroup", "name", "frequency_mhz", "outcome",
          "algorithm", "key_id", "emergency", "talkers")  # fmt: skip
DRAIN_S = 2.0  # `log off` and exit wait at most this long for the rows queued (the exit budget)
_FORMULA = ("=", "+", "-", "@")


def cell(text: str) -> str:
    """A text cell a spreadsheet won't read as a formula."""
    return "'" + text if text.startswith(_FORMULA) else text


class _Rows(logging.Handler):
    """The listener's handler: each record's row appended to the record's file."""

    def __init__(self, log: ActivityLog) -> None:
        super().__init__()
        self._log = log

    def emit(self, record: logging.LogRecord) -> None:
        marker = getattr(record, "drained", None)
        if marker is not None:
            marker.set()
            return
        self._log._write(record.path, record.row)  # type: ignore[attr-defined]

    def handleError(self, record: logging.LogRecord) -> None:  # noqa: N802 (logging's name)
        # `_write` reports its own failures; nothing else may stop the listener
        pass


class ActivityLog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.path: Path | None = None
        self.state = "off"
        self.lost = 0  # rows lost in ERROR since the last start
        self.error: str | None = None
        self._said = True  # the failure shown on the status line (`notice`)
        # rows queued for an earlier file (before `p25 log <new>` or `off`) whose write failed after it: counted and
        # said until `p25 log off` reports them
        self.lost_earlier = 0
        self._earlier: tuple[Path, str] | None = None  # that file and its error
        self._earlier_said = True
        self._queue: queue.SimpleQueue[logging.LogRecord] = queue.SimpleQueue()
        self._logger = logging.getLogger("tsdr.p25.activity")
        self._logger.propagate = False  # its rows never reach tsdr.log
        self._logger.setLevel(logging.INFO)
        self._logger.addHandler(logging.handlers.QueueHandler(self._queue))
        self._listener: logging.handlers.QueueListener | None = None

    # --- the console (main thread) ---

    def start(self, path: Path) -> str:
        """`p25 log <file>`: ON with the file, or ValueError with why not (it stays as it was)."""
        # an unknown `~name` stays as typed (Path.expanduser raises)
        path = Path(os.path.expanduser(path))
        if path.is_dir():
            raise ValueError(f"{path} is a directory")
        if not path.parent.is_dir():
            raise ValueError(f"no directory {path.parent}")
        if path.exists() and not path.is_file():
            raise ValueError(
                f"{path} is not a regular file"
            )  # a FIFO or a device could block the writer
        if path.exists() and not os.access(path, os.W_OK):
            raise ValueError(f"can't write {path}")
        if not path.exists() and not os.access(path.parent, os.W_OK | os.X_OK):
            raise ValueError(f"can't create a file in {path.parent}")
        with self._lock:
            if self._listener is None:
                self._listener = logging.handlers.QueueListener(self._queue, _Rows(self))
                self._listener.start()
            self.path, self.state, self.lost, self.error, self._said = path, "on", 0, None, True
        return f"P25 activity log: {path}"

    def stop(self) -> str:
        """`p25 log off`: the rows queued written first, then OFF; in ERROR, the rows lost said, an earlier file's
        too."""
        self.drain()
        with self._lock:
            was, lost, path = self.state, self.lost, self.path
            self.state, self.path = "off", None
            earlier = self._earlier_text()
            self.lost_earlier, self._earlier, self._earlier_said = 0, None, True
        if was == "off":
            text = "P25 activity log: off"
        elif was == "error":
            text = f"P25 activity log off ({path}: {lost} row{'s' if lost != 1 else ''} lost: {self.error})"
        else:
            text = f"P25 activity log off ({path})"
        return text + (f"; {earlier}" if earlier else "")

    def _earlier_text(self) -> str | None:
        if not self.lost_earlier or self._earlier is None:
            return None
        n, (path, err) = self.lost_earlier, self._earlier
        return f"{n} row{'s' if n != 1 else ''} for {path} lost ({err})"

    def drain(self, timeout: float = DRAIN_S) -> bool:
        """Wait (at most `timeout`) until every row queued so far is written."""
        if self._listener is None:
            return True
        done = threading.Event()
        record = logging.LogRecord("tsdr.p25.activity", logging.INFO, "", 0, "drain", None, None)
        record.drained = done
        self._queue.put(record)
        return done.wait(timeout)

    def shutdown(self, timeout: float = DRAIN_S) -> None:
        """At exit, after the decoders closed their calls: the rows written and the thread stopped before logging shuts
        down, within `timeout` (the exit budget: never waited on past it)."""
        deadline = time.monotonic() + timeout
        if not self.drain(timeout):
            # the rows still queued at the budget's end are lost: counted here (the queue holds the drain's mark too)
            logger.warning(
                "p25_activity_log_unwritten rows=%d path=%r",
                max(0, self._queue.qsize() - 1),
                str(self.path),
            )
        with self._lock:
            listener, self._listener = self._listener, None
        if listener is not None:
            listener.enqueue_sentinel()
            thread = listener._thread  # QueueListener.stop() joins it without a timeout
            if thread is not None:
                thread.join(max(0.0, deadline - time.monotonic()))

    def describe(self) -> str:
        with self._lock:
            earlier = self._earlier_text()
            if self.state == "off":
                text = "P25 activity log: off"
            elif self.state == "error":
                text = f"P25 activity log: {self.path}: ERROR ({self.error}); {self.lost} rows lost"
            else:
                text = f"P25 activity log: {self.path}"
        return text + (f"; {earlier}" if earlier else "")

    def notice(self) -> str | None:
        """Once: a write that failed, for the status line; an earlier file's too."""
        with self._lock:
            if not self._said and self.state == "error":
                self._said = True
                return f"P25 activity log: writing {self.path} failed ({self.error}); p25 log off"
            if not self._earlier_said and self._earlier is not None:
                self._earlier_said = True
                path, err = self._earlier
                return f"P25 activity log: writing {path} failed ({err}): its rows queued before the switch lost"
            return None

    # --- the decoders (pipeline threads: enqueue only) ---

    def row(self, radio: str, entry, talkers: tuple[int, ...]) -> None:
        """One call closed into a decoder's call log: a row queued when ON, counted as lost in ERROR."""
        with self._lock:
            state, path = self.state, self.path
            if state == "error":
                self.lost += 1
                return
        if state != "on" or path is None:
            return
        self._logger.info("row", extra={"path": path, "row": _row(radio, entry, talkers)})

    # --- the listener's thread ---

    def _write(self, path: Path, row: tuple[str, ...]) -> None:
        with self._lock:
            if self.state == "error" and path == self.path:
                self.lost += 1  # queued before the failure, after it in the file's order
                return
        out = io.StringIO()
        writer = csv.writer(out)
        try:
            # O_NONBLOCK: a FIFO put in the file's place opens at once or fails, never waits for a reader (Windows has
            # neither the flag nor such FIFOs); O_BINARY: Windows would otherwise turn the CSV's \r\n into \r\r\n
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NONBLOCK", 0)
            flags |= getattr(os, "O_BINARY", 0)
            fd = os.open(path, flags, 0o600)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise OSError(errno.EINVAL, "not a regular file")
                if st.st_size == 0:
                    writer.writerow(HEADER)
                writer.writerow(row)
                data = out.getvalue().encode()
                if os.write(fd, data) != len(data):
                    # a short write (a disk with room for part of it): the part taken back, never a torn row for the
                    # next one to join, and the row counted lost; the listener is the file's only writer here
                    os.ftruncate(fd, st.st_size)
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            finally:
                os.close(fd)
        except Exception as e:  # noqa: BLE001 - any failure is the row's (a cell it can't encode included); the
            # listener's thread must live on, and the row be counted
            with self._lock:
                if path != self.path or self.state != "on":
                    # a row queued for an earlier file (before a switch or `off`): its loss counted and said, the
                    # current file's state untouched
                    first = self._earlier is None or self._earlier[0] != path
                    self.lost_earlier += 1
                    self._earlier = (path, getattr(e, "strerror", None) or str(e))
                    if first:
                        self._earlier_said = False
                    logger.warning(
                        "p25_activity_log_failed path=%r error=%r earlier=1", str(path), e
                    )
                    return
                self.state, self.error, self.lost, self._said = (
                    "error",
                    getattr(e, "strerror", None) or str(e),
                    1,
                    False,
                )
            logger.warning("p25_activity_log_failed path=%r error=%r", str(path), e)


def _row(radio: str, e, talkers: tuple[int, ...]) -> tuple[str, ...]:
    """A call log entry as the CSV's cells: its own system's names."""
    system = e.system
    state = systems.get(*system) if system is not None else None
    tg = state.get(e.group) if state is not None else None
    name = (tg.shown_name or "") if tg is not None else ""
    named = []
    for u in talkers:
        unit = state.unit(u) if state is not None else None
        alias = format_alias(unit.alias) if unit is not None and unit.alias else ""
        named.append(format_unit(system, u) + (f" ({alias})" if alias else ""))
    emergency = bool(e.svcopts is not None and e.svcopts & 0x80)
    return (
        cell(radio),
        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e.start)),
        f"{max(0.0, e.end - e.start):.1f}",
        f"{system[0]:05X}" if system is not None else "",
        f"{system[1]:03X}" if system is not None else "",
        f"{e.nac:03X}" if e.nac is not None else "",
        str(e.group),
        cell(name),
        f"{e.frequency_hz / 1e6:.5f}" if e.frequency_hz is not None else "",
        e.outcome,
        f"0x{e.algid:02X}" if e.algid is not None else "",
        f"0x{e.kid:04X}" if e.kid is not None else "",
        "yes" if emergency else "",
        cell("; ".join(named)),
    )


_log = ActivityLog()


def get() -> ActivityLog:
    return _log


atexit.register(_log.shutdown)  # registered after logging's own: runs before logging.shutdown()
