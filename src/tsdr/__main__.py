import argparse
import contextlib
import gc
import logging
import platform
import signal
import socket
import sys
from pathlib import Path

from tsdr import __version__
from tsdr.core import storage
from tsdr.core.storage import config_dir
from tsdr.core.tracing import log_stats, span
from tsdr.headless import run_headless
from tsdr.radio.decoders.p25 import store as p25store
from tsdr.tui import tty
from tsdr.tui.app import TSDRApp
from tsdr.tui.doctor import run_doctor
from tsdr.tui.doctor.logbuffer import install_log_buffer
from tsdr.warmup import start_if_needed

_LOG_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s:%(lineno)d - %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


_LOGS_KEPT = 5  # tsdr.log and tsdr.log.1 .. .4: the sessions before survive a restart


def _rotate_logs(log_path: Path) -> None:
    try:
        # each move tried: a lookup takes any error for "no file", and the next move would replace it (R71-1's class)
        for i in range(_LOGS_KEPT - 2, 0, -1):
            older = log_path.with_name(f"{log_path.name}.{i}")
            with contextlib.suppress(FileNotFoundError):
                older.replace(log_path.with_name(f"{log_path.name}.{i + 1}"))
        with contextlib.suppress(FileNotFoundError):
            log_path.replace(log_path.with_name(f"{log_path.name}.1"))
    except OSError as e:  # a log that can't move is overwritten, as before
        print(f"tsdr: could not keep the previous log: {e}", file=sys.stderr)


def _configure_logging(verbose: bool) -> None:
    log_path = config_dir() / "tsdr.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _rotate_logs(log_path)
    logging.basicConfig(
        filename=str(log_path),
        filemode="w",
        level=logging.DEBUG if verbose else logging.INFO,
        format=_LOG_FORMAT,
        datefmt=_LOG_DATEFMT,
    )
    logging.getLogger("numba").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def _enable_stdout_logging(verbose: bool) -> None:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
    handler.addFilter(lambda r: not r.name.startswith("tsdr.core.tracing"))
    logging.getLogger().addHandler(handler)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TSDR - Terminal Software Defined Radio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
# Start normally
uv run tsdr

# Execute commands on startup
uv run tsdr -e "add rtl0 --type rtltcp --host localhost --port 1234 --frequency 101.1M"
uv run tsdr -e "add rtl0 --type rtltcp --host localhost --port 1234 --frequency 101.1M" \\
          -e "start rtl0" \\
          -e "demod WFM --device rtl0"
    """,
    )
    parser.add_argument(
        "-e",
        "--exec",
        action="append",
        dest="startup_commands",
        metavar="COMMAND",
        help="Execute command on startup (can be specified multiple times)",
    )
    parser.add_argument("--version", action="version", version=f"tsdr {__version__}")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without TUI; stream logs to stdout and read commands from stdin",
    )
    parser.add_argument(
        "--no-p25-db",
        action="store_true",
        help="Keep P25's talkgroups and choices in memory only (no p25.sqlite3 in the config directory)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log at DEBUG level (default: INFO). Affects both tsdr.log and --headless stdout.",
    )
    sub = parser.add_subparsers(dest="command")
    doctor_p = sub.add_parser("doctor", help="Diagnose terminal & environment capabilities")
    doctor_p.add_argument(
        "--check",
        action="store_true",
        help="Non-interactive: print a text report and exit (0=ok, 1=required failure)",
    )
    doctor_p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON diagnostics to stdout and exit (for sharing/upload)",
    )
    return parser


def _print_storage_notices() -> None:
    """What tsdr's files' saves and loads had to say that no screen showed: at exit, headless (Q170, L1)."""
    for text in storage.take_notices():
        print(f"tsdr: {text}", file=sys.stderr)


def main() -> None:
    args = _build_parser().parse_args()

    # The interactive doctor captures logs (incl. the probe round-trip) in memory
    # for its Logs tab; install the buffer before the probe so its output lands.
    if args.command == "doctor" and not (args.check or args.json):
        install_log_buffer()

    # Probe the terminal once, in cooked mode, before any Textual app grabs the
    # tty. TUI + doctor only; headless never touches the terminal.
    if not args.headless:
        tty.probe_capabilities()

    if args.command == "doctor":
        sys.exit(run_doctor(check=args.check, json_out=args.json))

    _configure_logging(verbose=args.verbose)
    if args.headless:
        _enable_stdout_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)

    # numba kernels compile on their first use, in tsdr's threads: compile them now in a
    # process of its own, the first time after an install (tsdr.warmup).
    warmup_proc = start_if_needed()
    if warmup_proc is not None:
        logger.info("numba_warmup_started pid=%d", warmup_proc.pid)

    if not args.no_p25_db:
        p25store.enable(config_dir())  # opened by the first P25 decoder

    mode = "headless" if args.headless else "tui"
    logger.info(
        "tsdr_starting version=%s mode=%s python=%s platform=%s hostname=%s",
        __version__,
        mode,
        platform.python_version(),
        platform.platform(terse=True),
        socket.gethostname(),
    )

    with span("startup"):
        if args.headless:
            code = run_headless(args.startup_commands or [])
            _print_storage_notices()
            sys.exit(code)

        # What exists now came from imports (modules, functions, classes) and
        # lives as long as the process. Frozen, later collections skip it,
        # which shortens their stop-the-world pauses (36 -> 13 ms for these
        # ~250k objects). The app's widgets are made afterwards, so they stay
        # collectable when they go.
        gc.collect()
        gc.freeze()
        with span("create_app"):
            app = TSDRApp(startup_commands=args.startup_commands or [])

    log_stats(phase="startup")

    # Textual handles SIGINT itself via on_unmount(); we only wire SIGTERM.
    def signal_handler(signum, frame):
        logger.info("signal_received signum=%s action=exit", signum)
        try:
            app.exit()
        except Exception as e:  # noqa: BLE001 - last-resort cleanup in signal handler
            logger.error("signal_exit_failed error=%r", e, exc_info=True)
            sys.exit(1)

    signal.signal(signal.SIGTERM, signal_handler)

    logger.info("app_run_starting")
    try:
        app.run()
    except Exception as e:
        logger.error("app_run_unhandled_exception error=%r", e, exc_info=True)
        raise
    finally:
        log_stats(phase="exit")
        logger.info("tsdr_exited")
        # done in the app's unmount; this reports it after the TUI has closed
        unsaved = p25store.shutdown()
        unsaved = unsaved or app.p25_unsaved
        if unsaved:
            print(
                f"tsdr: {unsaved} P25 database change(s) not saved (see tsdr.log)", file=sys.stderr
            )
        _print_storage_notices()


if __name__ == "__main__":
    main()
