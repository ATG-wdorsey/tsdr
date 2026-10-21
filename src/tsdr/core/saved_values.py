"""What a tsdr version may have saved that this one doesn't know (Q170, round 69): a mode, a decoder or another named
setting added or removed between versions. Each check returns what this version can use and names what it left out;
the stores keep a copy of the file before a save writes the cleaned entries (`storage.keep_copy`)."""

from __future__ import annotations

from typing import Any, get_args

from tsdr.core.demod_spec import DemodSpec
from tsdr.core.sdr.config import AnalogFilter, FFTWindow, LoOffset, TuningMode
from tsdr.core.sdr.samples_batch import SampleFormat
from tsdr.radio.audio_decoders import AUDIO_DECODERS, CARRIER_MODES
from tsdr.radio.decoders.fsk.profile import FRAMINGS
from tsdr.radio.decoders.fsk.tables import ALPHABETS
from tsdr.radio.decoders.sstv import MODES_BY_NAME
from tsdr.radio.registry import DEMODULATORS

DMR_SLOTS = ("1", "2", "both")
_NAMED: dict[str, tuple[str, ...]] = {
    "tuning_mode": get_args(TuningMode),
    "lo_offset": get_args(LoOffset),
    "analog_filter": get_args(AnalogFilter),
    "fft_window": get_args(FFTWindow),
    "sample_format": tuple(f.value for f in SampleFormat),
}


def mode_known(mode: str) -> bool:
    return mode.upper() == "RAW" or mode.upper() in DEMODULATORS


def spec(value: DemodSpec) -> tuple[DemodSpec, list[str]]:
    """`value` with the sub-settings this version doesn't know left out (`None`), and their names. The mode is left as
    it is: whether an unknown one is usable is the caller's to say (`mode_known`)."""
    left: dict[str, Any] = {}
    mode = value.mode.upper()
    if value.decoder is not None and (
        value.decoder.upper() not in AUDIO_DECODERS or mode not in CARRIER_MODES
    ):
        left["decoder"] = None
    if value.sstv_mode is not None and value.sstv_mode.lower() not in MODES_BY_NAME:
        left["sstv_mode"] = None
    if value.dmr_slot is not None and value.dmr_slot not in DMR_SLOTS:
        left["dmr_slot"] = None
    if value.fsk_alphabet is not None and value.fsk_alphabet not in ALPHABETS:
        left["fsk_alphabet"] = None
    if value.fsk_framing is not None and value.fsk_framing not in FRAMINGS:
        left["fsk_framing"] = None
    if not left:
        return value, []
    names = [f"{name} {getattr(value, name)!r}" for name in left]
    return value.model_copy(update=left), names


def device_fields(entry: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """A saved device (`devices.toml`'s table) with the named settings this version doesn't know left out (their
    defaults apply), and their names. The specs are checked after validation (`spec`)."""
    left = [
        name for name, allowed in _NAMED.items() if name in entry and entry[name] not in allowed
    ]
    if not left:
        return entry, []
    return {k: v for k, v in entry.items() if k not in left}, [
        f"{name} {entry[name]!r}" for name in left
    ]
