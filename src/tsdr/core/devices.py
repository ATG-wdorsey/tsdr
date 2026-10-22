from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from tsdr.core import saved_values, storage
from tsdr.core.demod_spec import DemodSpec

logger = logging.getLogger(__name__)

DEVICES_FILE = "devices.toml"


class PersistedDevice(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    type: str

    host: str | None = None
    port: int | None = None
    password: str | None = None
    user: str | None = None
    serial: str | None = None
    device_index: int | None = None
    driver: str | None = None
    antenna: str | None = None
    device_args: str | None = None
    path: str | None = None
    sample_format: str | None = None
    signal_freq_offset: float | None = None
    noise_level: float | None = None

    tuned_frequency: float | None = None
    tuning_mode: str | None = None
    lo_offset: str | None = None
    lo_offset_hz: float | None = None
    analog_filter: str | None = None
    analog_filter_hz: float | None = None
    analog_filter_fraction: float | None = None
    center_frequency: float | None = None
    sample_rate: float | None = None
    max_sample_rate: float | None = None
    rf_gain: float | None = None
    buffer_samples: int | None = None
    target_fps: float | None = None
    network_buffer_seconds: float | None = None
    channel_bandwidth: float | None = None
    fft_size: int | None = None
    fft_window: str | None = None
    spectrum_center: float | None = None
    spectrum_span: float | None = None

    audio_spec: DemodSpec | None = None
    # saved with demodulation off: the mode it had, which the next one changes from (Q155)
    kept_mode: str | None = None
    squelch_enabled: bool | None = None
    squelch_threshold_db: float | None = None
    squelch_hang_ms: float | None = None


def _known_specs(device: PersistedDevice) -> tuple[PersistedDevice, list[str]]:
    """The device's saved demodulator as this version can use it: an unknown mode means demodulation off (the mode kept
    for the next one, if known), unknown sub-settings left out."""
    left: list[str] = []
    update: dict[str, Any] = {}
    spec = device.audio_spec
    if spec is not None:
        if not saved_values.mode_known(spec.mode):
            left.append(f"mode {spec.mode!r}")
            update["audio_spec"] = None
        else:
            cleaned, names = saved_values.spec(spec)
            left += names
            if names:
                update["audio_spec"] = cleaned
    if device.kept_mode is not None and not saved_values.mode_known(device.kept_mode):
        left.append(f"mode {device.kept_mode!r}")
        update["kept_mode"] = None
    return (device.model_copy(update=update) if update else device), left


class DeviceStore:
    def __init__(self) -> None:
        self._devices: dict[str, PersistedDevice] = {}
        self._held: dict[str, PersistedDevice] = {}
        self._focused_id: str | None = None

    def snapshot(self, devices: list[PersistedDevice], focused: str | None) -> None:
        self._devices = {d.id: d for d in devices}
        # the devices this version couldn't restore stay in the file (R70-2: a newer version's type, then a rollback)
        for device_id, device in self._held.items():
            self._devices.setdefault(device_id, device)
        self._focused_id = focused if focused in self._devices else None
        self.save()

    def hold(self, device: PersistedDevice, why: str) -> None:
        """A saved device this version couldn't restore: kept in the file, not in the engine, and the user told."""
        if device.id not in self._held:
            self._held[device.id] = device
            storage.notice(f"{DEVICES_FILE}: device {device.id} {why}: kept in the file, not shown")

    def all(self) -> list[PersistedDevice]:
        return list(self._devices.values())

    @property
    def focused_id(self) -> str | None:
        return self._focused_id

    def load(self) -> None:
        data = storage.load_toml(DEVICES_FILE)
        focused = data.get("focused")
        self._focused_id = str(focused) if isinstance(focused, str) else None
        dropped = 0
        unknown: list[
            str
        ] = []  # settings another tsdr version saved that this one doesn't know (round 69)
        for entry in storage.tables(data, "device", DEVICES_FILE):
            entry, left = saved_values.device_fields(entry)
            try:
                device = PersistedDevice.model_validate(entry)
            except ValidationError as e:
                logger.warning("device_entry_invalid error=%r", e)
                dropped += 1
                continue
            device, left_specs = _known_specs(device)
            left += left_specs
            if left:
                unknown.append(f"device {device.id}: {', '.join(left)}")
            self._devices[device.id] = device
        if unknown:
            logger.warning("device_settings_unknown left=%r", unknown)
            storage.keep_copy(
                DEVICES_FILE, f"left out, not known to this version: {'; '.join(unknown)}"
            )
        if dropped:  # left out: the file as it was is kept (Q170)
            storage.keep_copy(
                DEVICES_FILE,
                f"{dropped} device entr{'y' if dropped == 1 else 'ies'} couldn't be read",
            )
        if self._focused_id and self._focused_id not in self._devices:
            self._focused_id = None

    def save(self) -> None:
        data: dict[str, Any] = {
            "device": [d.model_dump(exclude_none=True) for d in self._devices.values()],
        }
        if self._focused_id:
            data["focused"] = self._focused_id
        storage.save_toml(DEVICES_FILE, data)


_store: DeviceStore | None = None


def get_device_store() -> DeviceStore:
    if _store is None:
        raise RuntimeError("Device store not initialized")
    return _store


def init_device_store() -> DeviceStore:
    global _store
    _store = DeviceStore()
    _store.load()
    return _store
