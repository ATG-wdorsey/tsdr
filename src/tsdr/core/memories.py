from __future__ import annotations

import logging
import re
import uuid

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from tsdr.core import saved_values, storage
from tsdr.core.demod_spec import DemodSpec
from tsdr.core.sdr.engine import get_engine
from tsdr.core.tuning import active_demod_spec, save_previous_tune_state
from tsdr.radio.registry import DEMODULATORS

logger = logging.getLogger(__name__)

MODE_COLORS: dict[str, str] = {
    "RAW": "#abb2bf",
    "WFM": "#e06c75",
    "NFM": "#61afef",
    "AM": "#e5c07b",
    "USB": "#98c379",
    "LSB": "#c678dd",
    "CW": "#ffaf5f",
    "TETRA": "#56b6c2",
    "DMR": "#d19a66",
    "P25": "#ff79c6",
    "DAB": "#be5046",
    "FLEX": "#e06c75",
    "ADSB": "#61afef",
}

_DEFAULT_COLOR = "#888888"

_HEX = re.compile(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})")


def normalize_color(value: str) -> str:
    """A memory's color as `#rrggbb` (the form its readers parse), from `#rrggbb`, `rrggbb`, `#rgb` or `rgb`; else
    ValueError (Q165: a bad one saved ended the app at its next draw)."""
    m = _HEX.fullmatch(value.strip())
    if m is None:
        raise ValueError(f"not a color: {value!r} (use hex, e.g. #ff0000)")
    digits = m.group(1).lower()
    return "#" + (digits if len(digits) == 6 else "".join(c * 2 for c in digits))


class Memory(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    frequency: int
    name: str
    audio_spec: DemodSpec
    bandwidth: int
    tags: tuple[str, ...] = ()
    color: str | None = None

    @field_validator("color")
    @classmethod
    def _color(cls, value: str | None) -> str | None:
        return None if value is None else normalize_color(value)


def memory_color(memory: Memory) -> str:
    if memory.color is not None:
        return memory.color
    return MODE_COLORS.get(memory.audio_spec.mode, _DEFAULT_COLOR)


MEMORIES_FILE = "memories.toml"


class MemoryStore:
    def __init__(self) -> None:
        self._memories: dict[str, Memory] = {}

    def add(
        self,
        frequency: int,
        name: str,
        spec: DemodSpec,
        bandwidth: int,
        tags: tuple[str, ...] = (),
        color: str | None = None,
    ) -> Memory:
        memory_id = uuid.uuid4().hex[:8]
        memory = Memory(
            id=memory_id,
            frequency=frequency,
            name=name,
            audio_spec=spec,
            bandwidth=bandwidth,
            tags=tags,
            color=color,
        )
        self._memories[memory_id] = memory
        self.save()
        return memory

    def remove(self, memory_id: str) -> bool:
        if memory_id not in self._memories:
            return False
        del self._memories[memory_id]
        self.save()
        return True

    def rename(self, memory_id: str, new_name: str) -> Memory | None:
        old = self._memories.get(memory_id)
        if old is None:
            return None
        updated: Memory = old.model_copy(update={"name": new_name})
        self._memories[memory_id] = updated
        self.save()
        return updated

    def get(self, memory_id: str) -> Memory | None:
        return self._memories.get(memory_id)

    def all(self) -> list[Memory]:
        return sorted(self._memories.values(), key=lambda m: m.frequency)

    def find_by_tag(self, tag: str) -> list[Memory]:
        tag_lower = tag.lower()
        return sorted(
            (m for m in self._memories.values() if tag_lower in (t.lower() for t in m.tags)),
            key=lambda m: m.frequency,
        )

    def find_by_name(self, query: str) -> list[Memory]:
        query_lower = query.lower()
        return sorted(
            (m for m in self._memories.values() if query_lower in m.name.lower()),
            key=lambda m: m.frequency,
        )

    def find_by_prefix(self, prefix: str) -> list[Memory]:
        return [m for m in self._memories.values() if m.id.startswith(prefix)]

    def find_nearest(self, frequency: int, max_distance: int) -> Memory | None:
        best: Memory | None = None
        best_dist = max_distance + 1
        for m in self._memories.values():
            dist = abs(m.frequency - frequency)
            if dist <= max_distance and dist < best_dist:
                best = m
                best_dist = dist
        return best

    def tags(self) -> list[str]:
        seen: set[str] = set()
        for m in self._memories.values():
            seen.update(m.tags)
        return sorted(seen)

    def load(self) -> None:
        data = storage.load_toml(MEMORIES_FILE)
        dropped = 0
        unknown: list[str] = []
        for entry in storage.tables(data, "memory", MEMORIES_FILE):
            color = entry.get("color")
            if color is not None:
                try:
                    if not isinstance(color, str):  # a hand-edited `color = 123` (R67-2)
                        raise ValueError(color)
                    normalize_color(color)
                except ValueError:
                    # the memory kept, its mode's color used: a bad color must not cost the memory
                    logger.warning("memory_color_invalid id=%r color=%r", entry.get("id"), color)
                    entry = {k: v for k, v in entry.items() if k != "color"}
            try:
                memory = Memory.model_validate(entry)
            except ValidationError as e:
                logger.warning("memory_entry_invalid error=%r", e)
                dropped += 1
                continue
            # an unknown mode stays (a recall skips a mode it doesn't know), told and copied (R71-2); unknown
            # sub-settings go (round 69)
            if not saved_values.mode_known(memory.audio_spec.mode):
                unknown.append(
                    f"{memory.name}: mode {memory.audio_spec.mode!r} (recalled without it)"
                )
            spec, left = saved_values.spec(memory.audio_spec)
            if left:
                unknown.append(f"{memory.name}: {', '.join(left)} (left out)")
                memory = memory.model_copy(update={"audio_spec": spec})
            self._memories[memory.id] = memory
        if unknown:
            logger.warning("memory_settings_unknown left=%r", unknown)
            storage.keep_copy(MEMORIES_FILE, f"not known to this version: {'; '.join(unknown)}")
        if dropped:  # left out: the file as it was is kept before a save writes the rest (Q170)
            storage.keep_copy(
                MEMORIES_FILE,
                f"{dropped} memory entr{'y' if dropped == 1 else 'ies'} couldn't be read",
            )

    def save(self) -> None:
        data = {"memory": [m.model_dump(exclude_none=True) for m in self.all()]}
        storage.save_toml(MEMORIES_FILE, data)


_store: MemoryStore | None = None


def get_memory_store() -> MemoryStore:
    if _store is None:
        raise RuntimeError("Memory store not initialized")
    return _store


def init_memory_store() -> MemoryStore:
    global _store
    _store = MemoryStore()
    _store.load()
    return _store


def recall_memory(memory: Memory, device_id: str) -> None:
    """Tune to memory frequency and set demod mode."""
    engine = get_engine()
    context = engine.get_device(device_id)

    save_previous_tune_state(context)

    # All it stores applies, as a radio's memory does (the slot, deviation, decoder), also
    # in the mode already in use.
    if memory.audio_spec.mode in DEMODULATORS and memory.audio_spec != active_demod_spec(context):
        engine.set_audio_demod(device_id, memory.audio_spec)

    engine.update_device_config(
        device_id,
        tuned_frequency=float(memory.frequency),
        channel_bandwidth=int(memory.bandwidth),
    )
