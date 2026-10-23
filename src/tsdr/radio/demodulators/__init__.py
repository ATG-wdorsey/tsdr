from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np

from tsdr.core.events.events import DecodedMessage
from tsdr.core.sdr.datatypes import AudioBatch, DemodProfile, DemodStatus
from tsdr.radio.dsp.decimator import MultistageDecimator, smooth_decimation

# Fraction of Nyquist below which a post-decimation channel filter's cutoff
# must sit to keep the FIR transition band inside the passband.
NYQUIST_MARGIN = 0.95


@dataclass(frozen=True)
class ChannelFrontend:
    """Sized IQ front-end shared by the audio demodulators.

    See `design_channel_frontend`. `decimator` runs on the raw IQ; the demod
    then applies its own channel filter at `decimated_rate`.
    """

    decimator: MultistageDecimator
    decimation: int
    decimated_rate: float
    channel_bandwidth: float


def design_channel_frontend(
    sample_rate: float,
    audio_rate: float,
    channel_bandwidth: float,
    *,
    expected_input_size: int = 200_000,
) -> ChannelFrontend:
    """Size the front-end every audio demod (AM/NFM/CW/SSB/SSTV) runs before its
    own channel filter: a multistage decimator from the wideband IQ down to
    ~`audio_rate` that keeps 0.45 x the decimated rate either side of the
    channel free of folded signals, plus `channel_bandwidth` clamped to the
    decimated Nyquist.

    The decimation is the largest factor of 2, 3, 5 and 7 that keeps the
    decimated rate at or above `audio_rate` (or 1 when the input is already at
    or below it: narrowband network channels deliver ~12 kHz), so the cascade
    can split it into cheap stages; the decimated rate lands between
    `audio_rate` and ~1.2 x it.
    """
    decimation = smooth_decimation(sample_rate / audio_rate)
    decimated_rate = sample_rate / decimation
    decimator = MultistageDecimator(
        sample_rate,
        decimation,
        decimated_rate * 0.45,
        dtype=np.complex64,
        expected_input_size=expected_input_size,
    )
    return ChannelFrontend(
        decimator=decimator,
        decimation=decimation,
        decimated_rate=decimated_rate,
        channel_bandwidth=min(channel_bandwidth, decimated_rate * NYQUIST_MARGIN),
    )


class Demodulator(ABC):
    """Base class for all demodulators and decoders."""

    stereo_detected: bool = False
    DEFAULT_CHANNEL_BANDWIDTH: ClassVar[float] = 12_500
    # Post-decimation demods override with their decimated audio Nyquist cap;
    # the inf default applies to WFM (filters at native sample rate) and to
    # protocol decoders that ignore channel_bandwidth.
    MAX_CHANNEL_BANDWIDTH: ClassVar[float] = float("inf")

    LABEL: ClassVar[str] = ""
    MODULATION: ClassVar[str] = ""
    MESSAGE_TYPE: ClassVar[str | None] = None
    HAS_AUDIO: ClassVar[bool] = False
    HAS_TEXT: ClassVar[bool] = False
    # Its audio is decoded from a digital codec (AudioBatch.codec): never denoised.
    CODEC_AUDIO: ClassVar[bool] = False
    # The device it runs on, set by its stage: a decoder's own outputs may name it (the P25 activity log's radio)
    radio: str = ""
    # Whether that device's LO shows in its capture (`DeviceCapabilities.zero_if`), set by its stage: a decoder that
    # places a capture keeps the LO off channels there (P25: DESIGN-M4c section 5)
    zero_if: bool = False
    # and its rates (`DeviceCapabilities.sample_rates`: a list, or None) and `DeviceConfig.max_sample_rate`, set by its
    # stage too: what such a decoder suggests matches what its command would do (P25: R88-5)
    device_rates: tuple[float, ...] | None = None
    max_sample_rate: float | None = None
    # and whether the device's capture can move (a controllable tuner without a server's spectrum), set by its stage:
    # P25's systems view says what a site would hold only where choosing it can move the capture (DESIGN-M4c 12.16c)
    capture_movable: bool = True
    SIDEBAND: ClassVar[Literal["upper", "lower"] | None] = None
    FIXED_CHANNEL_BANDWIDTH: ClassVar[float | None] = None
    FIXED_SAMPLE_RATE: ClassVar[float | None] = None
    # Decodes channels across the capture, not only the dial's (P25 following calls): selects free
    # tuning, so the capture stays where it holds them while the dial moves.
    FREE_TUNING: ClassVar[bool] = False

    def __init__(self) -> None:
        self._audio_batches: list[AudioBatch] = []
        # Set when an audio decoder rides on this mode (radio.audio_decoders): the
        # demodulator then keeps its audio from before the squelch for it.
        self.tap_audio = False
        self._tapped: list[np.ndarray] = []

    def _install_channel_frontend(
        self, sample_rate: float, audio_rate: float, channel_bandwidth: float
    ) -> MultistageDecimator:
        """Build the shared IQ front-end, storing `channel_decimation`,
        `decimated_rate`, and the Nyquist-clamped `channel_bandwidth`; return the
        raw-IQ decimator. The caller holds it as `_decim` rather than the base
        setting it because `_decim`'s type varies by demod -- optional in WSJT, an
        int decimation factor in FSKDecoder -- so it can't be one base attribute."""
        frontend = design_channel_frontend(sample_rate, audio_rate, channel_bandwidth)
        self.channel_decimation = frontend.decimation
        self.decimated_rate = frontend.decimated_rate
        self.channel_bandwidth = frontend.channel_bandwidth
        return frontend.decimator

    @abstractmethod
    def demodulate(self, iq_samples: np.ndarray, capture_utc_s: float) -> None: ...

    @classmethod
    def profile(cls, *, mode: str, channel_bandwidth: float | None) -> DemodProfile:
        """Structural (desired-state) description for `mode` — no instance needed.

        The single source of the demod's fixed fields; `status()` carries the
        runtime ones. Derivable synchronously from (mode, config), so the UI can
        read it the instant config changes.
        """
        if cls.FIXED_CHANNEL_BANDWIDTH is not None:
            bw = cls.FIXED_CHANNEL_BANDWIDTH
        elif channel_bandwidth is not None:
            bw = channel_bandwidth
        else:
            bw = cls.DEFAULT_CHANNEL_BANDWIDTH
        return DemodProfile(
            label=cls._label_for(mode),
            modulation=cls.MODULATION,
            channel_bandwidth=bw,
            sample_rate=cls.FIXED_SAMPLE_RATE,
            has_audio=cls.HAS_AUDIO,
            has_text=cls.HAS_TEXT,
            message_type=cls.MESSAGE_TYPE,
            sideband=cls._sideband_for(mode),
            fixed_bandwidth=cls.FIXED_CHANNEL_BANDWIDTH is not None,
        )

    @classmethod
    def _label_for(cls, mode: str) -> str:
        return cls.LABEL

    @classmethod
    def _sideband_for(cls, mode: str) -> Literal["upper", "lower"] | None:
        return cls.SIDEBAND

    def status(self) -> DemodStatus:
        """Dynamic (actual-state) status. Thread-safe: callable from any thread.

        Called from the UI thread via `SDRDeviceContext.demod_status` and from
        the pipeline worker while it mutates demodulator state. Implementations
        must not iterate mutable containers without synchronization; prefer
        cached scalar fields updated by the worker on writes. Default: no
        dynamic fields.
        """
        return DemodStatus()

    @classmethod
    def bandwidth_override_on_mode_switch(cls, current_bw: float | None) -> float | None:
        """Return ``DEFAULT_CHANNEL_BANDWIDTH`` if `current_bw` doesn't fit this demod, else None.

        Used by the engine when the audio demod is swapped, to detect when an
        inherited bandwidth from the previous mode would exceed this demod's
        ``MAX_CHANNEL_BANDWIDTH`` (e.g. 200 kHz inherited from WFM into AM).
        Returning None means "keep the user's current bandwidth."
        """
        if current_bw is None or current_bw <= cls.MAX_CHANNEL_BANDWIDTH:
            return None
        return cls.DEFAULT_CHANNEL_BANDWIDTH

    def close(self) -> None:  # noqa: B027
        """Leaving this demodulator for good: its stage swaps it or is closed (the pipeline removed, the device's
        stages closed). P25 logs its calls and flushes its database here."""

    def reset(self) -> None:
        self._audio_batches.clear()
        self._tapped.clear()

    def set_channel_bandwidth(self, bandwidth: float) -> None:  # noqa: B027
        pass

    def set_sample_rate(self, rate: float) -> None:  # noqa: B027
        """Rebuild rate-dependent filter taps and helpers.

        Default no-op for protocol decoders that expect a spec-locked
        rate (DAB=2.048M, ADSB=2.4M, …) where a live switch is a user
        error.
        """
        pass

    def set_audio_slot(self, choice: str | None) -> None:  # noqa: B027
        """Which TDMA timeslot is heard (DMR; DemodSpec.dmr_slot). Default no-op."""
        pass

    def set_deviation(self, deviation: float | None) -> None:  # noqa: B027
        """Update FM peak deviation (None: the mode's own). NFM-only; default no-op elsewhere."""
        pass

    def set_de_emphasis(self, time_constant: float) -> None:  # noqa: B027
        """Update the broadcast de-emphasis time constant (seconds). WFM-only; no-op elsewhere."""
        pass

    def set_sstv_mode(self, name: str | None) -> None:  # noqa: B027
        """Force a specific SSTV submode (or clear). SSTV-only; no-op elsewhere."""
        pass

    def set_squelch(  # noqa: B027
        self, enabled: bool, threshold_db: float, hang_ms: float
    ) -> None:
        """Configure the audio squelch gate. Default no-op for modes that don't support it."""
        pass

    def set_tuned_frequency(self, frequency_hz: int) -> None:  # noqa: B027
        """Notify the demodulator of the current tuned center frequency.

        Optional hook for decoders (e.g. TETRA) that need to compare a
        network-announced downlink frequency against the currently tuned
        frequency to determine whether the user is on an MCCH or a TCH.
        Default implementation is a no-op.
        """
        pass

    def set_capture_center(self, frequency_hz: int) -> None:  # noqa: B027
        """Notify the demodulator of the hardware's capture center (its input is the capture
        shifted so the tuned frequency lies at 0 Hz). Optional hook for decoders that decode other
        channels inside the capture (P25 following granted calls). Default implementation is a no-op.
        """
        pass

    @property
    def audio_prebuffer_seconds(self) -> float:
        """Minimum prebuffer duration in seconds before audio playback starts."""
        return 0.15

    def _emit_audio(
        self,
        samples: np.ndarray,
        sample_rate: float,
        *,
        stereo: bool = False,
    ) -> None:
        """Buffer one AudioBatch for later retrieval via `get_audio()`."""
        self._audio_batches.append(
            AudioBatch(
                samples=samples,
                sample_rate=sample_rate,
                stereo=stereo,
                prebuffer_seconds=self.audio_prebuffer_seconds,
                codec=self.CODEC_AUDIO,
            )
        )

    def get_audio(self) -> list[AudioBatch]:
        batches = self._audio_batches
        self._audio_batches = []
        return batches

    def _tap(self, samples: np.ndarray) -> None:
        """Keep a copy of the audio before the squelch, at `decimated_rate`, for a decoder."""
        if self.tap_audio:
            self._tapped.append(samples.copy())

    def get_tapped_audio(self) -> list[np.ndarray]:
        tapped, self._tapped = self._tapped, []
        return tapped

    def get_messages(self) -> list[DecodedMessage]:
        return []

    def get_constellation(self) -> tuple[np.ndarray, str] | None:
        """Return (points, modulation_type) or None."""
        return None

    def channel_positions(self) -> tuple[tuple[int, int, float], ...]:
        """Channels decoded across the capture beside the dial's (P25's active calls), for their C/N: (the
        call's serial, its granted frequency, where it lies in the input from the dial, Hz). Pipeline thread."""
        return ()


__all__ = [
    "ChannelFrontend",
    "DemodProfile",
    "DemodStatus",
    "Demodulator",
    "design_channel_frontend",
]
