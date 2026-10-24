"""Where a P25 site's capture goes (DESIGN-M4c section 5): one rule for `c`, `p25 fit` and choosing a site. Pure: the
callers give the channels, the rate and whether the device's LO shows in its capture.

- **The rate is the user's:** `c` and choosing a site place only the center, at the rate as it is; `p25 fit` alone
  raises the rate (`fit_rate`, section 5.1), never lowers it.
- **The band:** the dial's (the control channel's): VHF, UHF, 700, 800 or 900 MHz (the owner, 2026-10-22); another
  band's channels, and one in none of them, stay outside.
- **The center:** a point of a grid within the dial's channel's reach at the rate (the half steps of the 12.5 kHz
  raster on a radio whose LO shows, so its DC falls between channels; 6.25 kHz on others). Of those that hold the dial's
  channel (with the receiver's error as a margin, R57-3): the most of the band's channels held; on a `zero_if` radio a
  center at least `LO_CLEAR_HZ` from every channel of the site before one that isn't; the nearest the held channels'
  middle; the lower.
- **The need** (`p25 fit`): the least rate at which one center holds every channel of the band: the LO-clear half step
  nearest their middle on a `zero_if` radio (so a raised rate keeps the LO clear), the 6.25 kHz point nearest it
  otherwise.
- **Channels kept off the LO only** (`avoid`): the site's Phase 2 channels heard count for the LO's place, not as
  channels to hold, until M5 follows Phase 2 calls (the owner, 2026-10-22: as M4b's R57-5).
- **The advice** (`advise`): what `c`'s reply and the panel say when channels stay outside (R88-5): `p25 fit` and its
  rate only when that rate holds more; else the missing setting, or the radio's maximum.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

CAPTURE_USABLE = 0.45  # the usable share of the capture (the decimation's and the analog filter's edges stay out)
CHANNEL_HALF_HZ = 6_250.0
# The LO (the hardware's DC, its leakage and near-DC products) this far from every channel of the site: 50 kHz from a
# channel's edge (the owner, 2026-10-20)
LO_CLEAR_HZ = 50_000.0 + CHANNEL_HALF_HZ
LO_SEARCH_STEPS = 400  # the need's LO-clear half step: up to 5 MHz either way
# The dial's channel kept this much (of its frequency) further inside the usable band than a channel's half width: the
# envelope's receiver error (review 56, L2)
DIAL_MARGIN_PPM = 2.5
RASTER_HZ = 12_500
GRID_HZ = 6_250
# P25's bands (Hz, from the vendors' sheets; the owner, 2026-10-22: 900 MHz its own), each [low, high)
BANDS = (
    ("VHF", 136_000_000, 174_000_001),
    ("UHF", 380_000_000, 520_000_001),
    ("700", 763_000_000, 806_000_000),
    ("800", 806_000_000, 870_000_001),
    ("900", 896_000_000, 941_000_001),
)
MS = 1_000_000


def band_of(hz: float) -> str | None:
    """The P25 band `hz` is in, by name; None for none of them."""
    for name, low, high in BANDS:
        if low <= hz < high:
            return name
    return None


def _reach(rate: float, hz: float, dial: float) -> float:
    """How far from a center a channel may be and still be held (as the decoder's `_inside` judges it), the dial's
    channel the receiver's error further in."""
    margin = DIAL_MARGIN_PPM * 1e-6 * dial if hz == dial else 0.0
    return CAPTURE_USABLE * rate - CHANNEL_HALF_HZ - margin


def _grid(low: float, high: float, zero_if: bool) -> range:
    """The grid's points from `low` to `high`, both included: the raster's half steps on a `zero_if` radio."""
    if zero_if:
        half = RASTER_HZ // 2
        return range(
            math.ceil((low - half) / RASTER_HZ) * RASTER_HZ + half,
            math.floor((high - half) / RASTER_HZ) * RASTER_HZ + half + 1,
            RASTER_HZ,
        )
    return range(
        math.ceil(low / GRID_HZ) * GRID_HZ, math.floor(high / GRID_HZ) * GRID_HZ + 1, GRID_HZ
    )


@dataclass(frozen=True)
class Placed:
    center: float
    held: tuple[int, ...]  # the band's channels held, ascending
    outside: tuple[int, ...]  # the band's channels not held
    other_band: tuple[int, ...]  # the site's channels in another band, or in none
    lo_clear: bool  # at least LO_CLEAR_HZ from every channel of the site (on any radio)


def band_channels(dial: int, channels: Iterable[int]) -> list[int]:
    """The site's channels in the dial's band (the dial's own included; the dial alone when it is in none),
    ascending."""
    return _split(dial, channels)[0]


def _split(dial: int, channels: Iterable[int]) -> tuple[list[int], list[int]]:
    """The site's channels (the dial's included) in the dial's band, and the others; each ascending, once."""
    band = band_of(dial)
    every = sorted(set(channels) | {dial})
    mine = (
        [f for f in every if band is not None and band_of(f) == band]
        if band is not None
        else [dial]
    )
    return mine, [f for f in every if f not in mine]


def center(
    dial: int, channels: Iterable[int], rate: float, zero_if: bool, avoid: Iterable[int] = ()
) -> Placed | None:
    """Section 5's center at `rate` for the site's `channels` (the dial's channel, the control channel, must be held;
    `avoid` only kept off the LO); None when no point of the grid holds it."""
    mine, others = _split(dial, channels)
    every = mine + others + [f for f in avoid if f not in mine and f not in others]
    reach = _reach(rate, dial, dial)
    if reach < 0:
        return None
    best: tuple | None = None
    for c in _grid(dial - reach, dial + reach, zero_if):
        held = [f for f in mine if abs(c - f) <= _reach(rate, f, dial)]
        if dial not in held:
            continue
        clear = all(abs(c - f) >= LO_CLEAR_HZ for f in every)
        key = (-len(held), zero_if and not clear, abs(c - (held[0] + held[-1]) / 2), c)
        if best is None or key < best[0]:
            best = (key, c, held, clear)
    if best is None:
        return None
    _, c, held, clear = best
    return Placed(
        float(c), tuple(held), tuple(f for f in mine if f not in held), tuple(others), clear
    )


def held_most(
    dial: int, channels: Iterable[int], rate: float, zero_if: bool
) -> tuple[int, int] | None:
    """(how many of the band's channels `center` holds at `rate`, how many the band has); None when no point of the
    grid holds the dial's channel. Section 5's first key only, so it needs no search of the grid: each channel is held
    by a run of its points (the dial's by all of them), and the count is the most runs that overlap (the systems view
    reads it for every site shown)."""
    band = band_of(dial)
    if band is None:
        mine = [dial]
    else:  # `_split`'s band channels, without the others (the bands don't overlap)
        low, high = next((lo, hi) for name, lo, hi in BANDS if name == band)
        mine = sorted({f for f in channels if low <= f < high} | {dial})
    reach = _reach(rate, dial, dial)
    if reach < 0:
        return None
    grid = _grid(dial - reach, dial + reach, zero_if)
    if not grid:
        return None
    start, step, last = grid.start, grid.step, len(grid) - 1
    # the points c with |c - f| <= reach, c - f a whole number of Hz: within floor(reach) of f (the dial's own reach
    # the receiver's error shorter)
    r_dial, r_other = math.floor(reach), math.floor(_reach(rate, dial + 1, dial))
    edges: list[tuple[int, int]] = []
    for f in mine:
        r = r_dial if f == dial else r_other
        first = max(0, -((start - (f - r)) // step))  # ceil((f - r - start) / step)
        end = min(last, (f + r - start) // step)
        if first <= end:
            edges += ((first, 1), (end + 1, -1))
    edges.sort()
    most = held = 0
    for _, d in edges:
        held += d
        if held > most:
            most = held
    return most, len(mine)


def _need_center(mine: Sequence[int], every: Sequence[int], zero_if: bool) -> float:
    """5.1's one center: the LO-clear half step nearest the band's channels' middle on a `zero_if` radio (ties: the
    lower; the nearest half step when none within LO_SEARCH_STEPS is clear), the 6.25 kHz point nearest it otherwise."""
    middle = (mine[0] + mine[-1]) / 2
    step, offset = (RASTER_HZ, RASTER_HZ // 2) if zero_if else (GRID_HZ, 0)
    lower = math.floor((middle - offset) / step) * step + offset
    candidates = sorted(
        (lower + k * step for k in range(-LO_SEARCH_STEPS, LO_SEARCH_STEPS + 2)),
        key=lambda c: (abs(c - middle), c),
    )
    if zero_if:
        for c in candidates:
            if all(abs(c - f) >= LO_CLEAR_HZ for f in every):
                return float(c)
    return float(candidates[0])


def need(
    dial: int, channels: Iterable[int], zero_if: bool, avoid: Iterable[int] = ()
) -> tuple[float, float]:
    """5.1's need: (the least rate at which one center holds every channel of the dial's band, that center)."""
    mine, others = _split(dial, channels)
    c = _need_center(mine, mine + others + list(avoid), zero_if)
    rate = max(
        (abs(c - f) + CHANNEL_HALF_HZ + (DIAL_MARGIN_PPM * 1e-6 * dial if f == dial else 0.0))
        / CAPTURE_USABLE
        for f in mine
    )
    return rate, c


def fit_rate(
    need_hz: float, current: float, rates: Sequence[float] | None, maximum: float | None
) -> tuple[float, str | None]:
    """5.1's rate for `p25 fit`: (the rate, why it isn't the need's when it falls short). Never lowered. A device with
    a list of rates: the lowest listed rate at or above the need, else its highest (`maximum` doesn't apply). Without
    a list: the need rounded up to a whole MS/s, never above `maximum` (the maximum itself when the whole rate is above
    it); without `maximum`, not raised."""
    if current >= need_hz:
        return current, None
    if rates:
        listed = sorted(rates)
        rate = next((r for r in listed if r >= need_hz), listed[-1])
        why = None if rate >= need_hz else "the device's highest rate"
    elif maximum is None:
        return current, "no max_sample_rate"
    else:
        whole = math.ceil(round(need_hz / MS, 9)) * MS
        rate = min(float(whole), maximum)
        why = None if rate >= need_hz else "max_sample_rate"
    return max(rate, current), why


@dataclass(frozen=True)
class Advice:
    low: int  # the band's channels of the site, lowest and highest
    high: int
    need: float  # the least rate that holds them all (5.1)
    rate: float  # the rate `p25 fit` would set (the current one when it can't raise it)
    center: (
        float | None
    )  # the center at that rate; None when nothing holds the dial's channel there
    more: bool  # that rate holds more of them than the current one: `p25 fit` helps
    short: str | None  # why that rate falls short of the need (`fit_rate`'s reason)
    fits_now: bool  # a center at the current rate holds them all: `c` is enough (R95-3)


def advise(
    dial: int,
    channels: Iterable[int],
    rate: float,
    zero_if: bool,
    rates: Sequence[float] | None,
    maximum: float | None,
    avoid: Iterable[int] = (),
) -> Advice:
    """R88-5's advice for a site at `rate` on a device (its listed `rates`, its `maximum` setting): the need, the rate
    `p25 fit` would set, its center, and whether it holds more than `rate` does."""
    channels, avoid = list(channels), list(avoid)
    mine = band_channels(dial, channels)
    need_hz, _ = need(dial, channels, zero_if, avoid)
    fit, short = fit_rate(need_hz, rate, rates, maximum)
    at_fit = center(dial, channels, fit, zero_if, avoid)
    now = center(dial, channels, rate, zero_if, avoid)
    more = False
    if fit > rate and at_fit is not None:
        more = len(at_fit.held) > (len(now.held) if now is not None else 0)
    return Advice(
        mine[0],
        mine[-1],
        need_hz,
        fit,
        None if at_fit is None else at_fit.center,
        more,
        short,
        now is not None and not now.outside,
    )
