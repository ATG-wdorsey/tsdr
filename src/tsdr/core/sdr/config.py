"""SDR configuration management.

Two config layers:
- SDRConfig: Engine-global settings (display, processing, audio)
- DeviceConfig: Per-device settings (hardware, queues, pipelines)
"""

from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Literal, TypedDict, Unpack, get_args

from tsdr.core.demod_spec import DemodSpec
from tsdr.core.sdr.samples_batch import SampleFormat
from tsdr.core.sdr.search import SearchConfig
from tsdr.core.units import MAX_HZ

TuningMode = Literal["center", "free"]
# Where the LO sits relative to the dial while demodulating; auto = below
# on zero-IF radios, off otherwise.
LoOffset = Literal["auto", "below", "above", "off"]
# The radio's analog (anti-alias) filter: track = a fraction of the sample
# rate, fixed = analog_filter_hz, off = the driver's own setting; auto =
# track on radios whose driver leaves the filter alone, off otherwise.
AnalogFilter = Literal["auto", "track", "fixed", "off"]
FFTWindow = Literal["hanning", "hamming", "blackman", "bartlett", "rectangular"]

# Floor for the spectrum view span, sized so the deepest server-provided
# frame (~1.8 kHz span) stretches at most 2x; for IQ devices it is purely a
# display crop.
MIN_SPECTRUM_SPAN_HZ = 1_000.0

# Analog filter width as a fraction of the sample rate when tracking it.
DEFAULT_ANALOG_FILTER_FRACTION = 0.8


class StageType(Enum):
    """Pipeline stage types."""

    AGC = "agc"
    FFT = "fft"
    SEARCH = "search"
    EVENT_EMITTER = "event_emitter"
    DEMODULATOR = "demodulator"
    DENOISER = "denoiser"
    FREQUENCY_SHIFT = "frequency_shift"
    RECORD = "record"


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable pipeline composition descriptor."""

    stages: tuple[StageType, ...]
    audio_spec: DemodSpec | None = None
    # RecordStage config: output path, optional (up, down) rational resample,
    # optional max sample count at which the stage self-terminates, the radio's
    # sample format (an 8-bit radio's samples are kept exactly), and the frequency a
    # resampled recording is centered on (the dial at its start; None: the capture's).
    record_path: str | None = None
    record_resample: tuple[int, int] | None = None
    record_max_samples: int | None = None
    record_sample_format: SampleFormat = SampleFormat.COMPLEX64
    record_center_hz: float | None = None
    squelch_enabled: bool = False
    squelch_threshold_db: float = -50.0
    squelch_hang_ms: float = 100.0


DEFAULT_PIPELINES: MappingProxyType[str, PipelineConfig] = MappingProxyType(
    {
        "visualization": PipelineConfig(
            stages=(StageType.AGC, StageType.FFT, StageType.SEARCH, StageType.EVENT_EMITTER)
        ),
    }
)


class DeviceConfigChanges(TypedDict, total=False):
    """Optional fields for device config updates."""

    tuned_frequency: float
    center_frequency: float
    tuning_mode: TuningMode
    lo_offset: LoOffset
    lo_offset_hz: float | None
    max_sample_rate: float | None
    analog_filter: AnalogFilter
    analog_filter_hz: float | None
    analog_filter_fraction: float
    sample_rate: float
    rf_gain: float
    auto_gain: bool
    enable_agc: bool
    bias_tee: bool
    buffer_samples: int | None
    target_fps: float
    queue_size: int
    channel_bandwidth: float | None
    fft_size: int
    fft_window: FFTWindow
    spectrum_center: float | None
    spectrum_span: float | None
    calculate_constellation: bool
    network_buffer_seconds: float
    pipelines: MappingProxyType[str, PipelineConfig]
    search: SearchConfig | None


# Broadcast FM de-emphasis time constants, in microseconds
WFM_DE_EMPHASIS_US = (50, 75)
# libFLAC's compression levels for recordings: 1 takes a quarter of a core at 16 MS/s
FLAC_LEVELS = range(9)
FLAC_DEFAULT_LEVEL = 1


class GlobalConfigChanges(TypedDict, total=False):
    """Optional fields for global config updates."""

    update_rate_fps: int
    spectrum_averaging: int
    dc_offset_correction: bool
    iq_imbalance_correction: bool
    audio_volume: float
    denoise: bool
    wfm_de_emphasis_us: int
    flac_level: int


@dataclass(frozen=True)
class DeviceConfig:
    """Immutable per-device configuration.

    Hardware and device-specific parameters. Each SDRDeviceContext
    owns its own DeviceConfig instance.
    """

    tuned_frequency: float = 100.0e6  # Hz, the dial / user intent
    center_frequency: float = 100.0e6  # Hz, hardware capture center (derived from the dial)
    # center: hardware follows every dial move; free: DSP offset until the band edge
    tuning_mode: TuningMode = "center"
    # LO side while demodulating, and its distance from the dial (None = sized
    # from the demodulator's channel); see tune_policy.lo_offset_for.
    lo_offset: LoOffset = "auto"
    lo_offset_hz: float | None = None
    # See analog_filter.target_bandwidth.
    analog_filter: AnalogFilter = "auto"
    analog_filter_hz: float | None = None
    analog_filter_fraction: float = DEFAULT_ANALOG_FILTER_FRACTION
    sample_rate: float = 2.4e6  # Samples/sec
    # The highest rate `p25 fit` may set on a device without a list of rates (DESIGN-M4c 5.1; None: not raised)
    max_sample_rate: float | None = None
    rf_gain: float = 30.0  # dB
    auto_gain: bool = False  # Disable AGC for consistent gain control
    enable_agc: bool = False  # Client-side RF gain AGC
    bias_tee: bool = False  # Antenna-port bias-T power (driver-dependent)
    buffer_samples: int | None = None  # Samples per read, None = auto from sample_rate/target_fps
    target_fps: float = 20.0  # Target UI update rate for auto buffer sizing
    queue_size: int = 15  # Max batches in sample queue
    channel_bandwidth: float | None = None  # Hz, None = demodulator default
    fft_size: int = 2**15  # Spectrum FFT window size (power of 2)
    fft_window: FFTWindow = "hanning"
    spectrum_center: float | None = (
        None  # View pan in Hz (free tuning mode only); None tracks the dial
    )
    spectrum_span: float | None = None  # View span in Hz; None = full band
    calculate_constellation: bool = False  # Enable constellation point collection from decoders
    # Pre-fill watermark for network-source jitter buffers (rtltcp, spyserver).
    # No-op for USB/file/mock devices. Lower → less latency, less jitter
    # tolerance; higher → more latency, more tolerance.
    network_buffer_seconds: float = 0.5
    pipelines: MappingProxyType[str, PipelineConfig] = field(default=DEFAULT_PIPELINES)
    search: SearchConfig | None = None  # an active SEARCH (core/sdr/search.py)

    def buffer_samples_for(self, delivered_rate: float) -> int:
        """Samples per read to hit `target_fps` at the device's delivered rate.

        Uses `delivered_rate` (the device's `actual_sample_rate`) rather than
        the configured `sample_rate` so reads stay sized to real throughput
        even before the engine has snapped `sample_rate` to a device-supported
        value. Without this a device that delivers far below the configured
        rate (e.g. a 12 kHz network channel against the 2.4 MHz default) would size its
        first read past its jitter-buffer capacity. Falls back to the
        configured rate when the device has not reported one yet (rate <= 0).
        """
        if self.buffer_samples is not None:
            return self.buffer_samples
        rate = delivered_rate if delivered_rate > 0 else self.sample_rate
        return int(rate / self.target_fps)

    @property
    def effective_buffer_samples(self) -> int:
        """Sample count per device read at the configured sample rate."""
        return self.buffer_samples_for(self.sample_rate)

    def with_changes(self, **kwargs: Unpack[DeviceConfigChanges]) -> DeviceConfig:
        return replace(self, **kwargs)

    def validate(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        # `not (0 < f <= MAX_HZ)`: NaN and infinity too (a hand-edited step of inf tuned to one).
        if not 0 < self.center_frequency <= MAX_HZ:
            raise ValueError(f"center_frequency must be positive, got {self.center_frequency}")
        if not 0 < self.tuned_frequency <= MAX_HZ:
            raise ValueError(f"tuned_frequency must be positive, got {self.tuned_frequency}")
        if self.tuning_mode not in get_args(TuningMode):
            raise ValueError(f"tuning_mode must be 'center' or 'free', got {self.tuning_mode}")
        if self.lo_offset not in get_args(LoOffset):
            raise ValueError(f"lo_offset must be one of {get_args(LoOffset)}, got {self.lo_offset}")
        if self.lo_offset_hz is not None and self.lo_offset_hz <= 0:
            raise ValueError(f"lo_offset_hz must be positive, got {self.lo_offset_hz}")
        if self.max_sample_rate is not None and self.max_sample_rate <= 0:
            raise ValueError(f"max_sample_rate must be positive, got {self.max_sample_rate}")
        if self.analog_filter not in get_args(AnalogFilter):
            raise ValueError(
                f"analog_filter must be one of {get_args(AnalogFilter)}, got {self.analog_filter}"
            )
        if self.analog_filter == "fixed" and self.analog_filter_hz is None:
            raise ValueError("analog_filter 'fixed' needs analog_filter_hz")
        if self.analog_filter_hz is not None and self.analog_filter_hz <= 0:
            raise ValueError(f"analog_filter_hz must be positive, got {self.analog_filter_hz}")
        if not 0.1 <= self.analog_filter_fraction <= 2.0:
            raise ValueError(
                f"analog_filter_fraction must be 0.1-2.0, got {self.analog_filter_fraction}"
            )
        if self.queue_size <= 0:
            raise ValueError(f"queue_size must be positive, got {self.queue_size}")
        if self.buffer_samples is not None and self.buffer_samples <= 0:
            raise ValueError(f"buffer_samples must be positive, got {self.buffer_samples}")
        if self.target_fps <= 0 or self.target_fps > 120:
            raise ValueError(f"target_fps must be between 1 and 120, got {self.target_fps}")
        if not 0.05 <= self.network_buffer_seconds <= 5.0:
            raise ValueError(
                f"network_buffer_seconds must be 0.05–5.0, got {self.network_buffer_seconds}"
            )
        if self.fft_size & (self.fft_size - 1) != 0:
            raise ValueError(f"fft_size must be power of 2, got {self.fft_size}")
        if self.search is not None:
            self.search.validate()
        if not 64 <= self.fft_size <= 65536:
            raise ValueError(f"fft_size must be between 64 and 65536, got {self.fft_size}")
        valid_windows = get_args(FFTWindow)
        if self.fft_window not in valid_windows:
            raise ValueError(f"fft_window must be one of {valid_windows}, got {self.fft_window}")
        if self.spectrum_span is not None and self.spectrum_span <= 0:
            raise ValueError(f"spectrum_span must be positive, got {self.spectrum_span}")
        if self.spectrum_center is not None and self.spectrum_center <= 0:
            raise ValueError(f"spectrum_center must be positive, got {self.spectrum_center}")


@dataclass(frozen=True)
class SDRConfig:
    """Immutable engine-global configuration.

    Processing, display, and audio parameters shared across all devices.
    The SDREngine owns one SDRConfig instance.
    """

    audio_volume: float = 0.8  # 0.0 to 1.0
    update_rate_fps: int = 20  # UI updates per second
    spectrum_averaging: int = 3  # Number of FFTs to average
    dc_offset_correction: bool = True  # Remove DC offset
    iq_imbalance_correction: bool = True  # Correct IQ imbalance
    denoise: bool = False
    wfm_de_emphasis_us: int = 50  # broadcast FM: 75 in the Americas and South Korea, 50 elsewhere
    flac_level: int = FLAC_DEFAULT_LEVEL  # recordings: libFLAC's compression level, 0-8

    def with_changes(self, **kwargs: Unpack[GlobalConfigChanges]) -> SDRConfig:
        return replace(self, **kwargs)

    def validate(self) -> None:
        if self.update_rate_fps <= 0:
            raise ValueError(f"update_rate_fps must be positive, got {self.update_rate_fps}")
        if self.wfm_de_emphasis_us not in WFM_DE_EMPHASIS_US:
            raise ValueError(f"wfm_de_emphasis_us must be 50 or 75, got {self.wfm_de_emphasis_us}")
        if self.flac_level not in FLAC_LEVELS:
            raise ValueError(f"flac_level must be 0-8, got {self.flac_level}")
