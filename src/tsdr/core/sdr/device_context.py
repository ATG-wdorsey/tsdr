import logging
import queue
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import replace
from enum import Enum
from queue import Queue
from typing import TYPE_CHECKING, Unpack

from tsdr.core.events.events import DecodedMessage
from tsdr.core.sdr.config import DeviceConfig, DeviceConfigChanges, PipelineConfig, SDRConfig
from tsdr.core.sdr.pipeline.pipeline import ProcessingPipeline
from tsdr.core.sdr.pipeline.stage_factory import create_stage, stage_type_of
from tsdr.core.sdr.pipeline.stages.demodulator_stage import DemodulatorStage
from tsdr.core.sdr.voice_squelch import VoiceSquelch
from tsdr.core.sdr.workers.io_worker import IOWorker
from tsdr.core.sdr.workers.pipeline_worker import PipelineWorker
from tsdr.core.tracing import traced
from tsdr.radio.audio_decoders import AUDIO_DECODERS
from tsdr.radio.registry import demod_profile as build_profile

logger = logging.getLogger(__name__)

DECODER_HISTORY_MAX = 5000

if TYPE_CHECKING:
    from tsdr.core.sdr.datatypes import DemodProfile, DemodStatus
    from tsdr.core.workers import WorkerHandle
    from tsdr.devices import DeviceParams, SDRDevice


def _offer_config(
    q: Queue,
    config: DeviceConfig | SDRConfig,
    newest: Mapping[type, DeviceConfig | SDRConfig],
) -> None:
    """Enqueue a config snapshot without ever losing the newest one.

    Snapshots are complete, so consumers only need the latest of each type.
    When a burst (held key, scroll wheel) overflows the bounded queue, collapse
    the backlog to one snapshot per pending type instead of dropping the
    incoming one, which would leave the worker on a stale config. The
    snapshots put back are the newest known (`newest`), not the drained ones:
    the worker drains this queue concurrently and may already hold a newer one
    than those left here.
    """
    try:
        q.put(config, block=False)
        return
    except queue.Full:
        pass
    drained: dict[type, DeviceConfig | SDRConfig] = {}
    try:
        while True:
            pending = q.get(block=False)
            drained[type(pending)] = pending
    except queue.Empty:
        pass
    drained[type(config)] = config
    for kind, snapshot in drained.items():
        snapshot = newest.get(kind, snapshot)
        try:
            q.put(snapshot, block=False)
        except queue.Full:
            logger.warning("config_queue_full type=%s", kind.__name__)


def active_decoder_of(pipelines: Mapping[str, PipelineConfig]) -> str | None:
    """The audio decoder riding on the active mode (`DemodSpec.decoder`), if any."""
    for pc in pipelines.values():
        if pc.audio_spec is not None and pc.audio_spec.decoder is not None:
            return pc.audio_spec.decoder.upper()
    return None


def active_mode_of(pipelines: Mapping[str, PipelineConfig]) -> str:
    """Demodulation mode named by `pipelines`, or "RAW" without one."""
    for pc in pipelines.values():
        if pc.audio_spec is not None:
            return pc.audio_spec.mode
    return "RAW"


def _close_stage(stage: object) -> None:
    close = getattr(stage, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception:  # noqa: BLE001 - stages can fail in arbitrary ways during teardown
        logger.exception("stage_close_failed stage=%s", type(stage).__name__)


class DeviceState(Enum):
    """Device state machine."""

    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


class SDRDeviceContext:
    """Complete context for a single SDR device.

    Encapsulates all state, configuration, and resources for one SDR device.
    Maintains the invariant that self.pipelines always reflects self.config.pipelines.
    """

    def __init__(
        self,
        device_id: str,
        device_type: str,
        params: DeviceParams,
        device: SDRDevice,
        device_config: DeviceConfig,
        sample_queue: Queue,
        control_queue: Queue,
        pipeline_control_queue: Queue,
        audio_queue: Queue,
        get_sdr_config: Callable[[], SDRConfig],
    ) -> None:
        self.device_id = device_id
        self.device_type = device_type
        self.params = params
        self.device = device

        self._device_config = device_config
        self._config_lock = threading.Lock()
        # Held from installing a config until the workers' queues have it, so
        # concurrent producers (UI thread, I/O-worker capability callback)
        # reach the workers in the order they installed their snapshots.
        self._publish_lock = threading.RLock()
        self.get_sdr_config = get_sdr_config

        self.pipelines: dict[str, ProcessingPipeline] = {}
        # The audio pipeline last removed (demodulation off): its squelch is the receiver's,
        # and the next demodulator starts with it; its mode is the one the next demodulator
        # changes from (SDREngine.set_audio_demod).
        self.kept_squelch: PipelineConfig | None = None

        self.io_worker: WorkerHandle | None = None
        self.pipeline_worker: WorkerHandle | None = None

        self.sample_queue = sample_queue
        self.control_queue = control_queue
        self.pipeline_control_queue = pipeline_control_queue
        self.audio_queue = audio_queue

        self.state = DeviceState.STOPPED
        self.error_message: str | None = None
        # Paused (Space): the radio keeps streaming and the I/O worker keeps reading, so
        # nothing backs up and resuming is instant; the pipeline worker drops the batches.
        # Capture time spent paused (and the instant of the last resume) let SEARCH's
        # clock skip the pause and the worker drop batches captured during it.
        self.paused = False
        self.paused_seconds = 0.0
        self.paused_at_utc = 0.0
        self.resumed_at_utc = 0.0
        # A recording's reads held while the P25 database loads (its reader waits: nothing dropped, DESIGN-M4c 12.15d)
        self.hold_reads = False
        # Guards state transitions the I/O worker makes from its own thread.
        self._state_lock = threading.Lock()
        # The last engine-wide config sent to the pipeline worker.
        self._global_config: SDRConfig | None = None

        # Runtime counters (written by I/O worker, read by stats stage)
        self.total_samples_read = 0
        self.dropped_samples = 0
        # The radio's analog filter width as last read back by the I/O worker
        # (None = unknown or not settable).
        self.analog_bandwidth_hz: float | None = None
        self.queue_high_water_mark = 0
        self.total_queue_drops = 0

        # Stereo status (set by demodulators)
        self.stereo: bool | None = None
        # Channels decoded across the capture (P25's active calls): (serial, granted frequency, offset from the
        # dial), replaced whole by the demodulator stage, measured one batch later by the stats stage.
        self.channel_positions: tuple[tuple[int, int, float], ...] = ()

        # VSQ, the voice squelch for SEARCH (fed and read by the pipeline worker)
        self.voice_squelch = VoiceSquelch(device_id)

        # Retained decoder output (written by pipeline worker, read by UI thread)
        self.decoder_history: deque[DecodedMessage] = deque(maxlen=DECODER_HISTORY_MAX)
        self.decoder_history_protocol: str | None = None
        self._history_lock = threading.Lock()

        # The pipeline worker that owns the stages, and the stages the config dropped
        # meanwhile, for it to close. A worker claims them when it is made, before its
        # thread starts, and only that worker's own teardown gives them up, whatever a
        # stop's join timeout says (an abandoned worker still runs its current batch).
        self._stage_owner: object | None = None
        self._retired_stages: list[object] = []
        self._retired_lock = threading.Lock()

        # Initial materialization
        self._materialize_pipelines()

    @property
    def config(self) -> DeviceConfig:
        """Thread-safe: callable from any thread."""
        with self._config_lock:
            return self._device_config

    @property
    def demod_profile(self) -> DemodProfile | None:
        """Structural (desired-state) profile of the active demod, from the spec.

        None when no audio demod is configured (RAW). Thread-safe.
        """
        mode = self.active_mode
        if mode == "RAW":
            return None
        profile = build_profile(mode, self.config.channel_bandwidth)
        decoder = active_decoder_of(self.config.pipelines)
        if decoder is not None:
            cls = AUDIO_DECODERS[decoder]
            profile = replace(
                profile,
                modulation=f"{profile.modulation} + {cls.LABEL}",
                message_type=cls.MESSAGE_TYPE,
            )
        return profile

    @property
    def demod_status(self) -> DemodStatus | None:
        """Live (actual-state) status of the running demodulator instance.

        Thread-safe: delegates to the demodulator's `status()`, which must
        itself be thread-safe.
        """
        for pipeline in self.pipelines.values():
            for stage in pipeline.stages:
                if isinstance(stage, DemodulatorStage):
                    return stage.demodulator.status()
        return None

    @property
    def active_mode(self) -> str:
        """Active demodulation mode name derived from config."""
        return active_mode_of(self.config.pipelines)

    def append_decoder_history(self, protocol: str, messages: tuple[DecodedMessage, ...]) -> None:
        """Retain sealed decoder messages; a protocol change resets the buffer.

        Partial (in-progress) messages are dropped — the widget rebuilds its live
        line from the next real partial, and keeping them would evict real history.
        Only text fields are kept: the panel never renders `data`, whose payloads
        (e.g. ADSB aircraft snapshots, DAB image bytes) would otherwise be pinned.
        """
        with self._history_lock:
            if protocol != self.decoder_history_protocol:
                self.decoder_history.clear()
                self.decoder_history_protocol = protocol
            self.decoder_history.extend(
                DecodedMessage(text=m.text, timestamp=m.timestamp, markup=m.markup)
                for m in messages
                if not m.partial
            )

    def snapshot_decoder_history(self) -> tuple[str | None, tuple[DecodedMessage, ...]]:
        with self._history_lock:
            return self.decoder_history_protocol, tuple(self.decoder_history)

    def drops(self, capture_utc_s: float) -> bool:
        """Whether the pipeline worker drops a batch: while paused, and one captured
        during a pause that is still queued at the resume (0.0 = not stamped)."""
        return self.paused or 0.0 < capture_utc_s < self.resumed_at_utc

    def start(self, worker_runner) -> None:
        """Start I/O and processing workers for this device."""
        if self.state != DeviceState.STOPPED:
            raise RuntimeError(f"Cannot start device in state {self.state}")
        if self.worker_owns_stages:
            # A second worker would run the stages beside the abandoned one.
            raise RuntimeError("Cannot start device while its last pipeline worker still runs")

        logger.info("device_starting device=%s type=%s", self.device_id, self.device_type)
        with self._state_lock:
            self.state = DeviceState.STARTING
            self.error_message = None
        self.paused = False
        self.paused_seconds = 0.0
        self.resumed_at_utc = 0.0

        logger.debug("io_worker_starting device=%s", self.device_id)
        io_worker_instance = IOWorker(device_context=self)
        self.io_worker = worker_runner.start_worker(
            worker_id=f"io_{self.device_id}", worker=io_worker_instance, daemon=False
        )

        if self.pipelines:
            logger.debug("pipeline_worker_launching device=%s", self.device_id)
            pipeline_worker_instance = PipelineWorker(device_context=self)  # claims the stages
            try:
                self.pipeline_worker = worker_runner.start_worker(
                    worker_id=f"pipeline_{self.device_id}",
                    worker=pipeline_worker_instance,
                    daemon=False,
                )
            except BaseException:
                self.release_stages(pipeline_worker_instance)
                raise

        with self._state_lock:
            # The I/O worker may already have failed to open the device.
            if self.state == DeviceState.STARTING:
                self.state = DeviceState.RUNNING
        logger.info("device_started device=%s state=%s", self.device_id, self.state.value)

    def mark_failed(self, error: str) -> bool:
        """Record that the I/O worker could not run the device.

        Called from the I/O worker thread. Returns False when a stop is already
        under way, in which case the failure needs no reporting.
        """
        with self._state_lock:
            if self.state not in (DeviceState.STARTING, DeviceState.RUNNING):
                return False
            self.state = DeviceState.ERROR
            self.error_message = error
        logger.warning("device_failed device=%s error=%r", self.device_id, error)
        return True

    def stop(self, worker_runner, timeout: float = 5.0) -> None:
        """Stop workers; the I/O worker's teardown closes the device.

        Ordering matters when the I/O worker is parked in a blocking
        device read (e.g. socket.recv via the jitter buffer): plain
        request_stop won't unblock it, so we call device.interrupt()
        to break pending I/O without freeing resources, then join.
        Resource cleanup is the I/O worker's job.
        """
        with self._state_lock:
            if self.state == DeviceState.STOPPED:
                return
            self.state = DeviceState.STOPPING
        logger.info("device_stopping device=%s", self.device_id)

        # Step 1: signal workers to stop iterating.
        if self.io_worker:
            self.io_worker.lifecycle.request_stop()
        if self.pipeline_worker:
            self.pipeline_worker.lifecycle.request_stop()

        # Step 2: unblock any in-flight read so the worker can observe
        # the stop flag. Doesn't free resources — close() does that, from
        # the I/O worker's teardown.
        self.device.interrupt()

        # Step 3: join workers.
        if self.io_worker:
            logger.debug("io_worker_stopping device=%s", self.device_id)
            try:
                worker_runner.stop_worker(f"io_{self.device_id}", timeout=timeout)
            except Exception as e:  # noqa: BLE001 - cleanup must not fail
                logger.warning("io_worker_stop_failed device=%s error=%r", self.device_id, e)
            self.io_worker = None

        if self.pipeline_worker:
            logger.debug("pipeline_worker_stopping device=%s", self.device_id)
            try:
                worker_runner.stop_worker(f"pipeline_{self.device_id}", timeout=timeout)
            except Exception as e:  # noqa: BLE001 - cleanup must not fail
                logger.warning("pipeline_worker_stop_failed device=%s error=%r", self.device_id, e)
            self.pipeline_worker = None

        # Snapshots offered before the stop never reached the workers. The next start
        # applies the current configs at setup, and one of these, applied after, would win
        # (a squelch changed while stopped ran at its old level). Offers are made under the
        # publish lock, and none once STOPPED.
        with self._publish_lock:
            self.state = DeviceState.STOPPED
            for q in (self.control_queue, self.pipeline_control_queue):
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
        # Stages retired while the worker ran are closed by its teardown, even when the
        # join above timed out and left it finishing its batch.
        logger.info("device_stopped device=%s", self.device_id)

    @traced("ctx.update_config")
    def update_config(
        self,
        *,
        expect: Callable[[DeviceConfig], bool] | None = None,
        **changes: Unpack[DeviceConfigChanges],
    ) -> bool:
        """Update device configuration (triggers hardware reconfiguration).

        Thread-safe: protects config reference swap with a lock.
        If pipelines config changed, re-materializes pipeline stages.
        `expect`, checked against the current config under the same lock,
        makes the update conditional: False, and nothing changed, if it fails.
        """
        with self._publish_lock:
            with self._config_lock:
                old_config = self._device_config
                if expect is not None and not expect(old_config):
                    return False
                new_config = old_config.with_changes(**changes)
                new_config.validate()
                self._device_config = new_config

            # Re-materialize pipelines if the pipeline config changed
            if new_config.pipelines is not old_config.pipelines:
                self._materialize_pipelines()

            if self.state != DeviceState.STOPPED:
                newest = self._newest_snapshots()
                _offer_config(self.control_queue, new_config, newest)
                _offer_config(self.pipeline_control_queue, new_config, newest)
        return True

    def _materialize_pipelines(self) -> None:
        """Sync self.pipelines with self.config.pipelines.

        Positional diff: reuse stage instances at matching positions
        to preserve accumulated state (FFT buffers, phase accumulators, etc.).
        """
        sdr_config = self.get_sdr_config()
        device_config = self.config
        pipeline_configs = device_config.pipelines

        # Update or create pipelines
        for name, pc in pipeline_configs.items():
            old_pipeline = self.pipelines.get(name)
            old_stages = old_pipeline.stages if old_pipeline else []

            new_stages = []
            for i, stage_type in enumerate(pc.stages):
                if i < len(old_stages):
                    try:
                        old_type = stage_type_of(old_stages[i])
                    except ValueError:
                        old_type = None
                    if old_type == stage_type:
                        new_stages.append(old_stages[i])
                        continue

                new_stages.append(
                    create_stage(
                        stage_type,
                        pc,
                        sdr_config,
                        device_config,
                        self.device_id,
                        name,
                    )
                )

            if old_pipeline is not None:
                # Close any old stages that weren't reused in new_stages
                dropped = [stage for stage in old_stages if stage not in new_stages]
                old_pipeline.stages = new_stages
                for old_stage in dropped:
                    self._retire_stage(old_stage)
            else:
                self.pipelines[name] = ProcessingPipeline(
                    pipeline_id=f"{self.device_id}_{name}",
                    device_id=self.device_id,
                    stages=new_stages,
                )

        # Remove pipelines no longer in config
        for name in list(self.pipelines):
            if name not in pipeline_configs:
                removed = self.pipelines.pop(name)
                for stage in removed.stages:
                    self._retire_stage(stage)

    def _retire_stage(self, stage: object) -> None:
        """Close a stage the config no longer has: at once when no pipeline worker owns
        the stages, else by the worker between batches or at its exit, since it may be
        inside the stage's `process` now (a recording's compressor closed under a write
        crashed tsdr)."""
        with self._retired_lock:
            if self._stage_owner is not None:
                self._retired_stages.append(stage)
                return
        _close_stage(stage)

    @property
    def worker_owns_stages(self) -> bool:
        """Whether a pipeline worker still owns this device's stages: from its making until
        its teardown, past a stop whose join timed out."""
        with self._retired_lock:
            return self._stage_owner is not None

    def claim_stages(self, worker: object) -> None:
        """A pipeline worker being made (before its thread starts) takes the stages. Two
        workers never run them: one already made and not yet torn down refuses this."""
        with self._retired_lock:
            if self._stage_owner is not None:
                raise RuntimeError("Cannot start device while its last pipeline worker still runs")
            self._stage_owner = worker

    def release_stages(self, worker: object) -> None:
        """`worker`'s teardown (its own thread, after its last batch), or a launch that
        failed: it closes the stages retired meanwhile, then gives up the stages, if it
        still owns them. It keeps them until nothing is left to close, so a restart
        can't run a new worker beside those closes. From then on a retired stage is
        closed by whoever retires it."""
        while True:
            with self._retired_lock:
                if self._stage_owner is not worker:
                    return
                stages, self._retired_stages = self._retired_stages, []
                if not stages:
                    self._stage_owner = None
                    return
            for stage in stages:
                _close_stage(stage)

    def close_retired_stages(self) -> None:
        """Close the stages retired while the worker runs: called by the pipeline worker
        between batches, so none of them is in use."""
        with self._retired_lock:
            stages, self._retired_stages = self._retired_stages, []
        for stage in stages:
            _close_stage(stage)

    def pipeline_holds(self, pipeline_name: str, stage: object) -> bool:
        """Whether the materialized pipeline `pipeline_name` still runs this stage instance.
        Exact under the publish lock, which every change of the pipelines holds."""
        pipeline = self.pipelines.get(pipeline_name)
        return pipeline is not None and any(s is stage for s in pipeline.stages)

    def close_all_stages(self) -> None:
        """Close every stage, for good: the device is being removed or the engine shut
        down (a recording still running gets its file finalized). A plain stop keeps the
        stages, and a recording carries on at the next start. Stages a worker still runs
        (a stop that timed out) are closed by it at its exit."""
        with self._publish_lock:
            pipelines, self.pipelines = self.pipelines, {}
            for pipeline in pipelines.values():
                for stage in pipeline.stages:
                    self._retire_stage(stage)

    def notify_global_config_change(self, config: SDRConfig) -> None:
        """Notify pipeline worker of a global config change."""
        with self._publish_lock:
            self._global_config = config
            if self.state != DeviceState.STOPPED:
                _offer_config(self.pipeline_control_queue, config, self._newest_snapshots())

    def _newest_snapshots(self) -> dict[type, DeviceConfig | SDRConfig]:
        newest: dict[type, DeviceConfig | SDRConfig] = {DeviceConfig: self.config}
        if self._global_config is not None:
            newest[SDRConfig] = self._global_config
        return newest

    def __str__(self) -> str:
        return (
            f"SDRDeviceContext({self.device_id}, type={self.device_type}, state={self.state.value})"
        )

    def __repr__(self) -> str:
        return self.__str__()
