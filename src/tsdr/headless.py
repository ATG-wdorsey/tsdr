import logging
import signal
import sys
import threading
import time
from argparse import Namespace

import tsdr.tui.commands  # noqa: F401  # trigger command self-registration
from tsdr.core.clock_sync import get_clock_sync_monitor, init_clock_sync_monitor
from tsdr.core.events.events import (
    DecoderOutputEvent,
    DeviceCapabilitiesChangedEvent,
    DeviceErrorEvent,
    DeviceStateChangedEvent,
    Event,
    PipelineChangedEvent,
    PipelineErrorEvent,
    RecordingFinishedEvent,
)
from tsdr.core.preferences import load_preferences
from tsdr.core.sdr.engine import SDREngine
from tsdr.radio.decoders.p25 import activity_log
from tsdr.radio.decoders.p25 import store as p25store
from tsdr.radio.decoders.p25 import systems as p25systems
from tsdr.tui.commands.base import Command
from tsdr.tui.commands.registry import COMMANDS, execute
from tsdr.tui.events.prefs_sync import PREFS_FIELDS, flush_prefs
from tsdr.tui.model import UIModel
from tsdr.tui.model.store import init_ui_store
from tsdr.tui.saved_state import restore_saved_state

logger = logging.getLogger(__name__)

_shutdown = threading.Event()


class _HeadlessExitCommand(Command):
    @property
    def description(self) -> str:
        return "Exit the application"

    def run(self, args: Namespace) -> str:
        _shutdown.set()
        return "Exiting..."


def _emit(line: str) -> None:
    print(line, flush=True)


def _on_device_state(event: Event) -> None:
    if not isinstance(event, DeviceStateChangedEvent):
        return
    _emit(
        f"EVENT device_state device={event.device_id} running={event.running} paused={event.paused}"
    )


def _on_device_error(event: Event) -> None:
    if not isinstance(event, DeviceErrorEvent):
        return
    _emit(f"EVENT device_error device={event.device_id} error={event.error!r}")


def _on_device_capabilities(event: Event) -> None:
    if not isinstance(event, DeviceCapabilitiesChangedEvent):
        return
    _emit(f"EVENT device_capabilities device={event.device_id} capabilities={event.capabilities}")


def _on_pipeline_changed(event: Event) -> None:
    if not isinstance(event, PipelineChangedEvent):
        return
    _emit(
        f"EVENT pipeline device={event.device_id} name={event.pipeline_name} "
        f"active={event.active} mode={event.mode!r}"
    )


def _on_pipeline_error(event: Event) -> None:
    if not isinstance(event, PipelineErrorEvent):
        return
    _emit(
        f"EVENT pipeline_error device={event.device_id} pipeline={event.pipeline_id} "
        f"stage={event.stage_name} error={event.error!r}"
    )


def _on_recording_finished(event: Event) -> None:
    if not isinstance(event, RecordingFinishedEvent):
        return
    _emit(
        f"EVENT recording_finished device={event.device_id} pipeline={event.pipeline_name} "
        f"path={event.path!r} samples={event.samples_written}"
    )


def _on_decoder_output(event: Event) -> None:
    if not isinstance(event, DecoderOutputEvent):
        return
    for msg in event.messages:
        _emit(
            f"EVENT decoder_output device={event.device_id} protocol={event.protocol} "
            f"text={msg.text!r}"
        )


def _subscribe_events(engine: SDREngine) -> None:
    bus = engine.event_bus
    bus.subscribe(DeviceStateChangedEvent, _on_device_state)
    bus.subscribe(DeviceErrorEvent, _on_device_error)
    bus.subscribe(DeviceCapabilitiesChangedEvent, _on_device_capabilities)
    bus.subscribe(PipelineChangedEvent, _on_pipeline_changed)
    bus.subscribe(PipelineErrorEvent, _on_pipeline_error)
    bus.subscribe(RecordingFinishedEvent, _on_recording_finished)
    bus.subscribe(DecoderOutputEvent, _on_decoder_output)


P25_LOAD_WAIT_S = 60.0


def _wait_for_p25_load() -> None:
    """A script's next line waits for the P25 database's load (DESIGN-M4c 12.15c), at most P25_LOAD_WAIT_S."""
    deadline = time.monotonic() + P25_LOAD_WAIT_S
    while not p25systems.ready() and time.monotonic() < deadline and not _shutdown.is_set():
        _shutdown.wait(0.05)


def _run_line(line: str) -> None:
    line = line.strip()
    if not line:
        return
    result = execute(line)
    if result:
        print(result, flush=True)


def _stdin_loop() -> None:
    for raw in sys.stdin:
        _wait_for_p25_load()  # a piped script's lines too (DESIGN-M4c 12.15d)
        _run_line(raw)
        if _shutdown.is_set():
            return
    _shutdown.set()


def _persist_prefs_on_change(old: UIModel, new: UIModel) -> None:
    if any(getattr(old, f) != getattr(new, f) for f in PREFS_FIELDS):
        flush_prefs(new)


def run_headless(startup_commands: list[str]) -> int:
    init_clock_sync_monitor()
    engine = SDREngine()
    # as the app starts: what headless saves comes from what was saved (Q173: from the defaults, its saves wrote them
    # over the user's [ui] and [tuning])
    model, _ = restore_saved_state(load_preferences())
    # PrefsSync (in TSDRApp) uses a Textual timer for debouncing; headless
    # has no message loop, so subscribe a synchronous persister instead.
    init_ui_store(model).subscribe(_persist_prefs_on_change)

    COMMANDS["exit"] = _HeadlessExitCommand()
    COMMANDS["quit"] = _HeadlessExitCommand()

    _subscribe_events(engine)

    def _on_signal(signum, frame) -> None:
        logger.info("signal_received signum=%s action=shutdown", signum)
        _shutdown.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    for line in startup_commands:
        _wait_for_p25_load()
        _run_line(line)
        if _shutdown.is_set():
            break

    if not _shutdown.is_set():
        threading.Thread(target=_stdin_loop, name="headless-stdin", daemon=True).start()
        _shutdown.wait()

    try:
        engine.shutdown(timeout=2.0)
    except Exception as e:  # noqa: BLE001 - last-resort cleanup
        logger.error("headless_shutdown_failed error=%r", e, exc_info=True)
    # after the decoders closed (their calls logged, their flushes queued): the final flush, 2 s at most
    unsaved = p25store.shutdown()
    activity_log.get().shutdown()  # the rows of the calls the decoders closed, written (2 s at most)
    if unsaved:
        print(f"tsdr: {unsaved} P25 database change(s) not saved (see tsdr.log)", file=sys.stderr)

    get_clock_sync_monitor().shutdown()

    return 0
