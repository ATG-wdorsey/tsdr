import math
import re
import time
from argparse import Namespace
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

from tsdr.core import clock_sync
from tsdr.core.sdr.device_context import SDRDeviceContext
from tsdr.core.sdr.engine import get_engine
from tsdr.core.sdr.exceptions import SDRException
from tsdr.core.sdr.pipeline.stages.demodulator_stage import DemodulatorStage
from tsdr.radio.decoders.p25 import activity_log, placement, rr_import, sites_import, systems
from tsdr.radio.decoders.p25 import store as p25store
from tsdr.radio.decoders.p25.decoder import P25Decoder, rate_text
from tsdr.radio.decoders.p25.systems import NOT_UNITS_FROM, Site, SystemState, is_unit
from tsdr.radio.decoders.p25.units import format_alias, format_unit
from tsdr.tui.commands._format import success
from tsdr.tui.commands.base import Command, CommandParser, Completion
from tsdr.tui.commands.sdr._utils import device_id_completions, get_focused_device_id
from tsdr.tui.markup import escape
from tsdr.tui.widgets.p25_panel import ago, counts_text, key_text, shown

_ON_OFF = {"on": True, "off": False}
ALIAS_MAX = 64


def decoder_of(context: SDRDeviceContext) -> P25Decoder | None:
    """The device's P25 decoder, or None."""
    for pipeline in context.pipelines.values():
        for stage in pipeline.stages:
            if isinstance(stage, DemodulatorStage) and isinstance(stage.demodulator, P25Decoder):
                return stage.demodulator
    return None


def _decoder(device_id: str) -> P25Decoder:
    """The device's P25 decoder, or raise SDRException."""
    decoder = decoder_of(get_engine().get_device(device_id))
    if decoder is None:
        raise SDRException("P25 isn't on this device: D 5 first")
    return decoder


def decoding(
    decoder: P25Decoder,
) -> tuple[
    tuple[int, int] | None,
    tuple[int, int, int] | None,
    tuple[int, frozenset[int], frozenset[int]] | None,
]:
    """What the decoder decodes now, as choosing a site and the systems view's "would hold" both read it (R102-1): (its
    system, its site's key (system ID, RFSS, site), `site_channels()`)."""
    sysid, rfss, number = decoder._site_sysid, decoder._rfss, decoder._site
    site = (
        (sysid, rfss, number)
        if sysid is not None and rfss is not None and number is not None
        else None
    )
    return decoder._system(), site, decoder.site_channels()


_NO_SYSTEM = "tune to a P25 control channel first (its broadcasts name the system)"
_LOADING = "P25 database loading: try again when it's loaded"
_IMPORT_CHUNK = 1_000  # rows per op (R48-7)


def _system(device_id: str) -> tuple[int, int]:
    """The system the device's P25 decoder has confirmed, or raise SDRException (Table C row 13; one deleted since:
    Table J)."""
    system = _decoder(device_id)._system()
    if (
        not systems.ready()
    ):  # the loading answer first: the paused decoder hasn't named a system yet (R99-2)
        raise SDRException(_LOADING)
    if system is None:
        raise SDRException(f"No P25 system: {_NO_SYSTEM}")
    if systems.deleted(system):
        raise SDRException(f"No P25 system: {_gone(system)}")
    return system


def _gone(system: tuple[int, int]) -> str:
    return f"{_key_text(system)} was deleted (it returns when its broadcasts confirm it again)"


def _change(
    system: tuple[int, int],
    op: Callable[[SystemState], object],
    done: str,
    result: Callable[[object], str] | None = None,
) -> str:
    """A user's change to `system` (DESIGN-M4b 6.3): applied, or refused while the database loads (DESIGN-M4c 12.15b);
    the reply (`done`, or `result` of what the op returned) says when the change won't be saved (read-only, failed)."""
    try:
        out = systems.user(system, op)
    except systems.DatabaseLoading:
        raise SDRException(_LOADING) from None
    except systems.SystemDeleted:
        raise SDRException(f"No P25 system: {_gone(system)}") from None
    return success(result(out) if result is not None else done) + _notice()


def _notice() -> str:
    """Once: why the user's changes aren't saved (the store's text escaped: it may hold a path or an OS error,
    R58-3)."""
    store = p25store.get()
    notice = store.notice() if store is not None else None
    return f" ({escape(notice)})" if notice else ""


def _groups(groups: list[int]) -> list[int]:
    """Talkgroup numbers as given, or raise SDRException for one outside 1-65,535 (3.3; R58-7)."""
    bad = [g for g in groups if not 1 <= g <= 65_535]
    if bad:
        raise SDRException(f"Not a talkgroup: {', '.join(map(str, bad))} (1 to 65535)")
    return groups


def _units(texts: list[str]) -> list[int]:
    """Unit IDs as given (decimal, or hex with 0x), or raise SDRException; the text isn't echoed (it may be a unit ID:
    9.3)."""
    out = []
    for t in texts:
        try:
            unit = int(t, 16) if t.lower().startswith("0x") else int(t) if t.isdecimal() else None
        except ValueError:
            unit = None
        if unit is None or not is_unit(unit):
            raise SDRException(
                f"Not a unit ID (1 to {NOT_UNITS_FROM - 1}, or 0x1 to 0x{NOT_UNITS_FROM - 1:X})"
            )
        out.append(unit)
    return out


UNITS_LISTED = 200  # `p25 units` lists at most this many (the panel's units view holds them all)


def _unit_list(system: tuple[int, int]) -> str:
    """The units view's order: this session's first, then the others; at most UNITS_LISTED lines."""
    table = systems.get(*system)
    if table is None:
        return "No units heard yet"
    session, others = table.unit_order()
    ids = session + others
    if not ids:
        return "No units heard yet"
    now = time.time()
    lines = []
    for unit in ids[:UNITS_LISTED]:
        u = table.unit(unit)
        if u is None:
            continue
        seen = (
            f"seen {ago(max(0.0, now - u.last_seen))} ago"
            if u.last_seen is not None
            else "never heard"
        )
        lines.append(
            f"  {format_unit(system, unit):>8} "
            + ("[cyan]watched[/]    " if u.watch else "[dim]not watched[/]")
            + (f"  {escape(format_alias(u.alias))}" if u.alias else "")
            + (f"  TG {u.last_group}" if u.last_group is not None else "")
            + f"  {seen}  {u.transmissions} tx"
        )
    if len(ids) > UNITS_LISTED:
        lines.append(
            f"  … and {len(ids) - UNITS_LISTED} more (the P25 panel's units view lists them all)"
        )
    return "\n".join(lines)


def _activity(file: str | None) -> str:
    """`p25 log <file>|off` (9.4, Table F): the console's, set once per session; the path checked here."""
    log = activity_log.get()
    if file is None:
        return escape(log.describe())
    if file == "off":
        return success(escape(log.stop()))
    try:
        return success(escape(log.start(Path(file))))
    except ValueError as e:
        raise SDRException(f"P25 activity log: {e}") from e


def _parse_system(text: str) -> tuple[int, int]:
    """`--system WACN-SYSID`, in hex as RadioReference shows them (BEE00-2A1)."""
    try:
        wacn, sysid = (int(part, 16) for part in text.split("-"))
    except ValueError:
        raise SDRException(f"Not a system: {text} (WACN-SYSID in hex, e.g. BEE00-2A1)") from None
    if not (0 <= wacn < 1 << 20 and 0 <= sysid < 1 << 12):
        raise SDRException(f"Not a system: {text} (a 5-digit WACN and a 3-digit system ID, in hex)")
    return wacn, sysid


def _import(device_id: str, path: str, system_text: str | None, follow: str | None) -> str:
    """`p25 import <file>`: a sites CSV (DESIGN-M4c section 4) or a RadioReference talkgroup export, told apart by the
    header. A talkgroup export goes into the system (DESIGN-M4b 7.1): its target captured before the file is read,
    chunks of 1,000 rows, each one op; an import never deletes."""
    heard = _decoder(device_id)._system()  # P25 mode must be on (R49-5)
    try:
        raw = Path(path).expanduser().read_bytes()
    except OSError as e:
        raise SDRException(f"Can't read {path}: {e.strerror}") from None
    if sites_import.is_sites(raw):
        return _import_sites(path, raw, system_text, follow)
    if system_text is not None:
        system = _parse_system(system_text)
    elif heard is not None and not systems.deleted(heard):
        system = heard
    elif heard is not None:
        raise SDRException(f"No P25 system: {_gone(heard)}, or name the system with --system")
    else:
        raise SDRException(f"No P25 system: {_NO_SYSTEM}, or name the system with --system")
    try:
        parsed = rr_import.parse(raw)
    except rr_import.NotImportable as e:
        raise SDRException(f"Can't import {path}: not a talkgroups or sites CSV ({e})") from None
    if not systems.ready():
        raise SDRException(_LOADING)
    on = None if follow is None else _ON_OFF[follow]
    new = updated = 0
    for i in range(0, len(parsed.rows), _IMPORT_CHUNK):
        chunk = parsed.rows[i : i + _IMPORT_CHUNK]
        try:
            # an import naming its system with --system may make it again after a deletion (Table J)
            counts = systems.user(
                system,
                partial(SystemState.import_rows, rows=chunk, fields=parsed.fields, follow=on),
                makes=system_text is not None,
            )
        except (
            systems.DatabaseLoading
        ):  # not after the check above: the load comes once, when P25 starts
            raise SDRException(_LOADING) from None
        except systems.SystemDeleted:
            raise SDRException(
                f"No P25 system: {_gone(system)}, or name the system with --system"
            ) from None
        n, u = cast(tuple[int, int], counts)
        new, updated = new + n, updated + u
    parts = [f"{len(parsed.rows)} talkgroups", f"{new} new, {updated} updated"]
    if parsed.skipped:
        lines = ", ".join(map(str, parsed.skipped[:10])) + (
            " ..." if len(parsed.skipped) > 10 else ""
        )
        parts.append(f"{len(parsed.skipped)} rows skipped (lines {lines})")
    if parsed.repeated:
        groups = ", ".join(map(str, parsed.repeated[:10])) + (
            " ..." if len(parsed.repeated) > 10 else ""
        )
        parts.append(f"{len(parsed.repeated)} repeated, the last row kept ({groups})")
    where = f"WACN {system[0]:05X} SYS {system[1]:03X}"
    return success(f"Imported into {where}: " + "; ".join(parts)) + _notice()


def _import_sites(path: str, raw: bytes, system_text: str | None, follow: str | None) -> str:
    """A sites CSV (DESIGN-M4c sections 3-4): each system's sites replaced (S2), one op per system; nothing imported
    when a row is refused."""
    if system_text is not None or follow is not None:
        raise SDRException("A sites CSV names its own systems: no --system or --follow")
    try:
        parsed = sites_import.parse(raw)
    except sites_import.NotImportable as e:
        raise SDRException(f"Can't import {path}: {e}") from None
    if not systems.ready():
        raise SDRException(_LOADING)
    lines = []
    for key, given in parsed.items():
        try:
            counts = systems.user(
                key,
                partial(SystemState.import_sites, sites=given.sites, name=given.name),
                makes=True,
            )
        except systems.DatabaseLoading:
            raise SDRException(_LOADING) from None
        where = f"WACN {key[0]:05X} SYS {key[1]:03X}" + (
            f" ({escape(given.name)})" if given.name else ""
        )
        new, updated, removed = cast(tuple[int, int, int], counts)
        done = f"{new} new, {updated} updated, {removed} removed"
        lines.append(f"Imported sites into {where}: {len(given.sites)} sites ({done})")
    return success("\n".join(lines)) + _notice()


def _db() -> str:
    """`p25 db`: the file, its state, the counts, the last write."""
    store = p25store.get()
    if store is None:
        return "P25 database: not used (memory only: --no-p25-db, TSDR_REDACT_UNIT_IDS=1, or a test harness)"
    # the path and the reason escaped: either may hold brackets (R58-3)
    lines = [
        f"P25 database: {escape(str(store.path))}",
        f"  state: {store.state.replace('_', '-')}",
    ]
    if store.reason:
        lines.append(f"  why: {escape(store.reason)}")
    tables = systems.known()
    lines.append(f"  in memory: {len(tables)} systems, {sum(len(t) for t in tables)} talkgroups")
    n = store.not_saved()
    lines.append(f"  changes not saved: {n}" if n else "  every change saved")
    if store.last_write is not None:
        lines.append(
            f"  last write: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(store.last_write))}"
        )
    return "\n".join(lines)


_NO_SITE = "No P25 site heard yet (its control channel and grants give its channels)"


def _movable(device_id: str) -> float:
    """The device's sample rate, or raise SDRException when its capture can't be moved."""
    context = get_engine().get_device(device_id)
    caps = context.device.capabilities
    if not caps.frequency_controllable or caps.provides_spectrum:
        raise SDRException("This device's capture can't be moved")
    return context.config.sample_rate


def _site(device_id: str) -> tuple[int, frozenset[int], frozenset[int]]:
    """The site the device's P25 decoder decodes (its dial, its channels, the channels only kept off the LO), or raise
    SDRException."""
    site = _decoder(device_id).site_channels()
    if site is None or not site[1]:
        raise SDRException(_NO_SITE)
    return site


def _mhz(hz: float) -> str:
    """A channel or center in MHz: four decimals, five when the 6.25 kHz grid needs them (769.40625)."""
    text = f"{hz / 1e6:.5f}"
    return text[:-1] if text.endswith("0") else text


def _rate(rate: float) -> str:
    """The capture's own rate in MS/s, as set (a need is rounded up instead: `rate_text`)."""
    return f"{rate / 1e6:.1f}"


def _rates(need: float, rate: float) -> tuple[str, str]:
    """A need and the capture's rate in MS/s, two decimals when one would print both alike (R57-2: "needs 2.6, the
    capture is 2.6")."""
    needs, capture = rate_text(need), _rate(rate)
    if needs == capture:
        needs, capture = f"{math.ceil(round(need / 1e4, 6)) / 100:.2f}", f"{rate / 1e6:.2f}"
    return needs, capture


def _placed_text(placed: placement.Placed, need: float, rate: float, why: str | None) -> str:
    """Section 5's reply: the center, how many of the band's channels are held, those outside by frequency and why."""
    total = len(placed.held) + len(placed.outside)
    text = f"{_mhz(placed.center)} MHz, " + (
        (f"all {total} channels held" if total != 1 else "its one channel held")
        if not placed.outside
        else f"{len(placed.held)} of {total} channels held"
    )
    if placed.outside:
        needs, capture = _rates(need, rate)
        text += f"; outside: {', '.join(map(_mhz, placed.outside))} (the site needs {needs} MS/s, the capture is "
        text += f"{capture}{'; ' + why if why else ''})"
    if placed.other_band:
        text += f"; another band: {', '.join(map(_mhz, placed.other_band))}"
    return text


def center_on_site(device_id: str) -> str:
    """`c` while P25 runs (the owner, 2026-10-20; DESIGN-M4c section 5): the capture's center for the site at its rate
    as it is (the rate is the user's: only `p25 fit` raises it), the control channel held. The status line's text, or
    raise SDRException."""
    rate = _movable(device_id)  # a capture that can't move is refused first
    dial, channels, avoid = _site(device_id)
    engine = get_engine()
    context = engine.get_device(device_id)
    caps = context.device.capabilities
    placed = placement.center(dial, channels, rate, caps.zero_if, avoid)
    if placed is None:
        raise SDRException(f"No center at {_rate(rate)} MS/s holds the control channel")
    engine.update_device_config(device_id, center_frequency=placed.center, tuning_mode="free")
    if not placed.outside:
        return "P25: capture centered on the site: " + _placed_text(placed, 0.0, rate, None)
    advice = placement.advise(
        dial, channels, rate, caps.zero_if, caps.sample_rates, context.config.max_sample_rate, avoid
    )
    return "P25: capture at " + _placed_text(placed, advice.need, rate, _remedy(advice))


def _remedy(advice: placement.Advice) -> str:
    """R88-5: `p25 fit` named only when the rate it would set holds more of the site's channels; else what keeps it
    from raising the rate."""
    if advice.more:
        return "p25 fit"
    if advice.short == "no max_sample_rate":
        return "config --max-sample-rate lets p25 fit raise it"
    return "the device's maximum"


def _fit(device_id: str) -> str:
    """`p25 fit` (DESIGN-M4c section 5.1): the rate raised to the need's (never lowered; a listed rate, or a whole
    MS/s up to `max_sample_rate`), then the center at it (section 5), the dial staying on the control channel."""
    rate = _movable(device_id)
    dial, channels, avoid = _site(device_id)
    engine = get_engine()
    context = engine.get_device(device_id)
    caps = context.device.capabilities
    need, _ = placement.need(dial, channels, caps.zero_if, avoid)
    new_rate, short = placement.fit_rate(
        need, rate, caps.sample_rates, context.config.max_sample_rate
    )
    placed = placement.center(dial, channels, new_rate, caps.zero_if, avoid)
    if placed is None:
        raise SDRException(f"No center at {_rate(new_rate)} MS/s holds the control channel")
    changes: dict = {"center_frequency": placed.center, "tuning_mode": "free"}
    if new_rate != rate:
        changes["sample_rate"] = new_rate
    engine.update_device_config(device_id, **changes)
    why = {
        "no max_sample_rate": "not raised: set config --max-sample-rate for this device",
        "max_sample_rate": "its max_sample_rate",
        "the device's highest rate": "the device's highest rate",
    }.get(short or "")
    return success(f"Capture {_placed_text(placed, need, new_rate, why)}, {_rate(new_rate)} MS/s")


_KEY_FORM = re.compile(r"[0-9A-Fa-f]{1,5}-[0-9A-Fa-f]{1,3}")


_key_text = key_text


def _shown(state: SystemState) -> str:
    """A system as the user knows it (DESIGN-M4c 12.11, the panel's `shown`). Plain text: escaped where a reply is
    markup (an error's text is escaped where it is shown)."""
    return shown(state.key, state.name)


def _find_system(text: str) -> SystemState:
    """A system as `BEE00-152` (WACN-SYSID in hex), its name (case ignored), or its name's unique beginning, among those
    known (DESIGN-M4c section 6, 12.13c); or raise SDRException (while the store loads nothing is known yet). The
    callers have checked that P25 is on the device (12.15a)."""
    if not systems.ready():
        raise SDRException(_LOADING)
    if _KEY_FORM.fullmatch(text):
        key = _parse_system(text)
        state = systems.get(*key)
        if state is None:
            raise SDRException(f"No system {_key_text(key)} known")
        return state
    want = text.lower()
    named = [(s, s.name.lower()) for s in systems.known() if s.name]
    # an exact name wins over a longer one it begins (12.13c)
    hits = [s for s, name in named if name == want]
    if not hits:
        hits = [s for s, name in named if name.startswith(want)]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise SDRException(f"No system named {text} (BEE00-152, or a system's name)")
    raise SDRException(
        f"{text} names {len(hits)} systems: {', '.join(sorted(_shown(s) for s in hits))}"
    )


def _find_site(state: SystemState, text: str) -> Site:
    """A site of the system as `RFSS-site`, or its site number when its sites have one RFSS (section 6)."""
    # the system's own system ID before an adjacent site's announced with another; a copy under its lock
    rows = sorted(state.site_list(), key=lambda r: r.sysid != state.key[1])
    if re.fullmatch(r"\d{1,3}-\d{1,3}", text):
        rfss, number = map(int, text.split("-"))
        hits = [r for r in rows if (r.rfss, r.site) == (rfss, number)]
    elif re.fullmatch(r"\d{1,3}", text):
        hits = [r for r in rows if r.site == int(text)]
        if len({r.rfss for r in hits}) > 1:
            raise SDRException(
                f"Site {text} is in more than one RFSS of {_shown(state)}: give it as RFSS-site"
            )
    else:
        raise SDRException(f"Not a site: {text} (RFSS-site, e.g. 1-4, or the site's number)")
    if not hits:
        raise SDRException(f"No site {text} in {_shown(state)}")
    return hits[0]  # the system's own system ID before an adjacent site announced with another


def _site_text(site: Site) -> str:
    """Plain text, as `_shown`."""
    return f"{site.rfss}-{site.site}" + (f" ({site.name})" if site.name else "")


def _sites(device_id: str, system_text: str | None) -> str:
    """`p25 sites [<system>]`: the system's sites, heard and imported (DESIGN-M4c section 2); without one, the system
    the device's decoder has confirmed."""
    state: SystemState | None
    if system_text is not None:
        _decoder(device_id)  # P25 on the device (12.15a)
        state = _find_system(system_text)
    else:
        key = _system(device_id)
        if not systems.ready():
            raise SDRException(_LOADING)
        state = systems.get(*key)
        if state is None:
            raise SDRException(f"No sites known for {_key_text(key)}")
    rows = state.site_list()  # by key, a copy under its lock
    if not rows:
        return f"{escape(_shown(state))}: no sites known"
    lines = [f"{escape(_shown(state))}: {len(rows)} site{'s' if len(rows) != 1 else ''}"]
    for r in rows:
        bands = sorted(
            {b for f in (*r.control, *r.voice) if (b := placement.band_of(f)) is not None}
        )
        parts = [escape(_site_text(r))]
        if r.county:
            parts.append(escape(r.county))
        parts.append(
            "NAC ?"
            if r.imported and r.nac is None
            else (f"NAC {r.nac:03X}" if r.nac is not None else "")
        )
        if r.imported:
            parts.append(
                f"control {';'.join(_mhz(f) for f in r.control)}, {len(r.voice)} voice, {'/'.join(bands)}"
            )
        if r.heard:
            parts.append(f"heard on {_mhz(r.cc_hz)}" if r.cc_hz else "heard")
            parts.append("adjacent" if r.adjacent else "its own")
        lines.append("  " + ", ".join(x for x in parts if x))
    return "\n".join(lines)


def _choose_site(device_id: str, system_text: str, site_text: str) -> str:
    """`p25 site <system> <site>`: the system and site named by text, then `choose_site`."""
    _decoder(device_id)
    _movable(device_id)  # a capture that can't move is refused before the names are looked up
    state = _find_system(system_text)
    site = _find_site(state, site_text)
    return choose_site(device_id, state.key, (site.sysid, site.rfss, site.site))


def choose_site(device_id: str, system: tuple[int, int], key: tuple[int, int, int]) -> str:
    """Choosing a site (DESIGN-M4c section 6, Table I, S7), from `p25 site` and the systems view's Enter: the dial to
    its control channel (12.13a: `Site.control_channel`), the capture's center by section 5 at the rate as it is, free
    tuning: one reconfiguration. The decoder then meets a retune as in M4a. The status line's text, or raise
    SDRException."""
    decoder = _decoder(device_id)
    rate = _movable(device_id)
    if not systems.ready():
        raise SDRException(_LOADING)
    state = systems.get(*system)
    if state is None:
        raise SDRException(f"No system {_key_text(system)} known")
    site = state.sites.get(key)
    if site is None:
        raise SDRException(f"No site {key[1]}-{key[2]} in {_shown(state)}")
    decoded_system, decoded_site, current = decoding(decoder)
    decoded = current if decoded_system == system and decoded_site == key else None
    plan = site.plan(clock_sync.now_utc_seconds(), decoded)
    if plan is None:
        raise SDRException(
            f"Site {_site_text(site)} of {_shown(state)} has no control channel known"
        )
    dial, channels, avoid = plan
    engine = get_engine()
    context = engine.get_device(device_id)
    caps = context.device.capabilities
    placed = placement.center(dial, channels, rate, caps.zero_if, avoid)
    if placed is None:
        raise SDRException(
            f"No center at {_rate(rate)} MS/s holds the control channel {_mhz(dial)}"
        )
    engine.update_device_config(
        device_id, tuned_frequency=dial, center_frequency=placed.center, tuning_mode="free"
    )
    need, why = 0.0, None
    if placed.outside:  # Table I (R89-3): the need, and `p25 fit` when it would hold more (R88-5)
        advice = placement.advise(
            dial,
            channels,
            rate,
            caps.zero_if,
            caps.sample_rates,
            context.config.max_sample_rate,
            avoid,
        )
        need, why = advice.need, _remedy(advice)
    return success(
        f"Site {escape(_site_text(site))} of {escape(_shown(state))}: the dial on {_mhz(dial)}, the capture at "
        + _placed_text(placed, need, rate, why)
    )


def _delete_system(device_id: str, system_text: str, yes: bool) -> str:
    """`p25 system delete <system> [--yes]` (DESIGN-M4c section 8, 12.11): without `--yes`, what would go; with it,
    everything that is the system's, from memory at once and from the file in one transaction. P25 on the device
    (12.15a); refused while the store loads (12.15b)."""
    _decoder(device_id)
    state = _find_system(system_text)
    shown, key = escape(_shown(state)), state.key
    what = counts_text(len(state.sites), len(state), state.unit_count())
    if not yes:
        again = escape(
            f"p25 system delete {_key_text(key)} --yes"
        )  # the key: a name may need quotes (R96-4)
        return f"Would delete {shown}: {what}, with their names and choices ({again})"
    try:
        systems.delete_system(key)
    except (
        systems.DatabaseLoading
    ):  # not after `_find_system`'s check: the load comes once, when P25 starts
        raise SDRException(_LOADING) from None
    return success(f"Deleted {shown}: {what}") + _notice()


class P25Command(Command):
    @property
    def description(self) -> str:
        return "P25 trunking: the talkgroups followed, their names, the database (also the P25 panel's keys, Tab)"

    def configure(self, parser: CommandParser) -> None:
        sub = parser.add_subparsers(dest="subcommand")
        follow = sub.add_parser("follow", help="follow <TG>... on|off, or follow all|none")
        follow.add_argument("targets", nargs="+")
        new = sub.add_parser("new", help="whether newly heard talkgroups are followed")
        new.add_argument("state", choices=sorted(_ON_OFF))
        rescan = sub.add_parser(
            "rescan", help="look again at a talkgroup's next encrypted call (its keys kept)"
        )
        rescan.add_argument("groups", nargs="+", type=int)
        rescan.add_argument(
            "--forget",
            action="store_true",
            help="instead forget what was learned of its encryption (its keys, a flag known wrong)",
        )
        priority = sub.add_parser(
            "priority",
            help="priority <TG>|none: the talkgroup whose calls take the second channel at once (it's followed)",
        )
        priority.add_argument("target")
        alias = sub.add_parser("alias", help="alias <TG> <name>, or alias <TG> --clear")
        alias.add_argument("group", type=int)
        alias.add_argument("name", nargs="*")
        alias.add_argument("--clear", action="store_true", help="remove the alias")
        delete = sub.add_parser(
            "delete", help="delete <TG>...: forget the talkgroups (heard again, they start afresh)"
        )
        delete.add_argument("groups", nargs="+", type=int)
        imp = sub.add_parser(
            "import", help="import <file>: a RadioReference talkgroup CSV (names), or a sites CSV"
        )
        imp.add_argument("file")
        imp.add_argument("--system", help="the system, WACN-SYSID in hex (default: the one heard)")
        imp.add_argument(
            "--follow", choices=sorted(_ON_OFF), help="follow the new talkgroups or not"
        )
        sub.add_parser("talkgroups", help="list the talkgroups heard")
        unit = sub.add_parser(
            "unit",
            help="unit watch <ID>... on|off (follow its calls), unit alias <ID> <name>|--clear (a name beginning with"
            " '-': unit alias <ID> -- <name>), unit delete <ID>...",
        )
        unit.add_argument("action", choices=("watch", "alias", "delete"))
        unit.add_argument("words", nargs="+")
        unit.add_argument("--clear", action="store_true", help="remove the alias")
        sub.add_parser("units", help="list the units heard and named (this session's first)")
        sub.add_parser(
            "fit", help="raise the capture's rate as the site needs, and center it on the site"
        )
        sites = sub.add_parser(
            "sites", help="sites [<system>]: a system's sites, heard and imported"
        )
        sites.add_argument("system", nargs="?")
        site = sub.add_parser(
            "site",
            help="site <system> <site>: tune its control channel and center the capture on it (system as BEE00-152 "
            "or its name; site as RFSS-site, or the site's number)",
        )
        site.add_argument("system")
        site.add_argument("site")
        system = sub.add_parser(
            "system",
            help="system delete <system> [--yes]: forget everything of the system (--yes to do it)",
        )
        system.add_argument("action", choices=("delete",))
        system.add_argument("system")
        system.add_argument("--yes", action="store_true", help="delete it (without: what would go)")
        sub.add_parser("db", help="the P25 database: its file, its state, what isn't saved")
        log = sub.add_parser(
            "log",
            help="log <file>: a CSV row per call heard (the activity log); log off; log: its state",
        )
        log.add_argument("file", nargs="?")
        for name in (
            "follow",
            "new",
            "rescan",
            "priority",
            "alias",
            "delete",
            "import",
            "talkgroups",
            "unit",
            "units",
            "fit",
            "sites",
            "site",
            "system",
        ):
            sub.choices[name].add_argument("--device", dest="device_id")

    def run(self, args: Namespace) -> str:
        if not args.subcommand:
            return self.help_text()
        if args.subcommand == "db":
            return _db()
        if args.subcommand == "log":
            return _activity(args.file)
        device_id = getattr(args, "device_id", None) or get_focused_device_id()
        if args.subcommand == "system":
            return _delete_system(device_id, args.system, args.yes)
        if args.subcommand == "sites":
            return _sites(device_id, args.system)
        if args.subcommand == "site":
            return _choose_site(device_id, args.system, args.site)
        if args.subcommand == "fit":
            return _fit(device_id)
        if args.subcommand == "import":
            return _import(device_id, args.file, args.system, args.follow)
        system = _system(device_id)
        if args.subcommand == "follow":
            return self._follow(system, args.targets)
        if args.subcommand == "new":
            on = _ON_OFF[args.state]
            return _change(
                system,
                lambda st: st.set_follow_new(on),
                f"Newly heard talkgroups: {'followed' if on else 'not followed'}",
            )
        if args.subcommand == "rescan":
            numbers = _groups(args.groups)
            groups = ", ".join(map(str, numbers))

            def rescan(st: SystemState) -> None:
                for group in numbers:
                    st.rescan(group, forget=args.forget)

            if args.forget:
                return _change(system, rescan, f"Encryption forgotten: {groups}")
            return _change(system, rescan, f"Looked at again at the next encrypted call: {groups}")
        if args.subcommand == "priority":
            if args.target == "none":
                return _change(system, lambda st: st.set_priority(None), "No priority talkgroup")
            if not args.target.isdigit():
                raise SDRException("Usage: p25 priority <TG>, or p25 priority none")
            (group,) = _groups([int(args.target)])
            return _change(
                system,
                lambda st: st.set_priority(group),
                f"Priority talkgroup: TG {group} (followed)",
            )
        if args.subcommand == "alias":
            _groups([args.group])
            name = systems.one_line(" ".join(args.name)).strip()
            if args.clear == bool(name):
                raise SDRException("Usage: p25 alias <TG> <name>, or p25 alias <TG> --clear")
            if len(name) > ALIAS_MAX:
                raise SDRException(f"An alias is at most {ALIAS_MAX} characters")
            done = (
                f"TG {args.group}: alias '{escape(name)}'"
                if name
                else f"TG {args.group}: alias cleared"
            )
            return _change(system, lambda st: st.set_alias(args.group, name or None), done)
        if args.subcommand == "delete":
            numbers = _groups(args.groups)

            def deleted(gone: object) -> str:
                had = cast(list[int], gone)
                missing = [g for g in numbers if g not in had]
                text = f"Deleted: {', '.join(map(str, had))}" if had else "Nothing deleted"
                return text + (f" (no row for {', '.join(map(str, missing))})" if missing else "")

            return _change(
                system,
                lambda st: st.delete(numbers),
                f"Deleted: {', '.join(map(str, numbers))}",
                deleted,
            )
        if args.subcommand == "unit":
            return self._unit(system, args.action, args.words, args.clear)
        if args.subcommand == "units":
            return _unit_list(system)
        if args.subcommand == "talkgroups":
            table = systems.get(*system)
            rows = table.rows() if table is not None else []
            if table is None or not rows:
                return "No talkgroups heard yet"
            return "\n".join(
                f"  TG {t.group:<6} "
                f"{'[cyan]followed[/]' if table.follows(t.group) else '[dim]not followed[/]'}"
                + (f"  {escape(t.shown_name)}" if t.shown_name else "")
                + "".join(f"  ALGID 0x{alg:02X} key 0x{kid:04X}" for alg, kid, _ in t.key_list())
                for t in rows
            )
        raise SDRException(f"Unknown subcommand: {args.subcommand}")

    @staticmethod
    def _unit(system: tuple[int, int], action: str, words: list[str], clear: bool) -> str:
        """`p25 unit watch|alias|delete` (9.2, Table G rows 3-5)."""
        if action == "watch":
            *texts, state = words
            if state not in _ON_OFF or not texts:
                raise SDRException("Usage: p25 unit watch <ID>... on|off")
            units = _units(texts)
            on = _ON_OFF[state]

            def watch(st: SystemState) -> None:
                for u in units:
                    st.set_watch(u, on)

            shown = ", ".join(format_unit(system, u) for u in units)
            return _change(system, watch, f"Unit {shown}: {'watched' if on else 'not watched'}")
        if action == "alias":
            (unit,) = _units(words[:1])
            name = systems.one_line(" ".join(words[1:])).strip()
            if clear == bool(name):
                raise SDRException(
                    "Usage: p25 unit alias <ID> <name>, or p25 unit alias <ID> --clear"
                )
            if len(name) > ALIAS_MAX:
                raise SDRException(f"An alias is at most {ALIAS_MAX} characters")
            who = format_unit(system, unit)
            done = (
                f"Unit {who}: alias '{escape(format_alias(name))}'"
                if name
                else f"Unit {who}: alias cleared"
            )
            return _change(system, lambda st: st.set_unit_alias(unit, name or None), done)
        units = _units(words)

        def deleted(gone: object) -> str:
            had = cast(list[int], gone)
            missing = len(units) - len(had)
            text = (
                f"Deleted: unit {', '.join(format_unit(system, u) for u in had)}"
                if had
                else "Nothing deleted"
            )
            return text + (f" ({missing} without a row)" if missing else "")

        return _change(system, lambda st: st.delete_units(units), "Units deleted", deleted)

    @staticmethod
    def _follow(system: tuple[int, int], targets: list[str]) -> str:
        if targets in (["all"], ["none"]):
            on = targets == ["all"]
            table = systems.get(*system)
            watched = len(table.watched()) if table is not None else 0
            still = (
                f"; {watched} watched unit{'s' if watched != 1 else ''} still followed"
                if watched
                else ""
            )
            return _change(
                system,
                lambda st: st.set_all(on),
                "Following every talkgroup heard, and newly heard ones"
                if on
                else "Following none, nor newly heard ones" + still,
            )
        *texts, state = targets
        if state not in _ON_OFF or not texts or not all(g.isdecimal() for g in texts):
            raise SDRException("Usage: p25 follow <TG>... on|off, or p25 follow all|none")
        groups = _groups([int(g) for g in texts])
        on = _ON_OFF[state]

        def follow(st: SystemState) -> None:
            for group in groups:
                st.set_follow(group, on)

        return _change(
            system,
            follow,
            f"TG {', '.join(map(str, groups))}: {'followed' if on else 'not followed'}",
        )

    def complete(
        self,
        tokens: list[str],
        prefix: str,
        *,
        flag: str | None = None,
        subcommand: str | None = None,
    ) -> list[Completion]:
        if flag == "--device":
            return device_id_completions(prefix)
        if subcommand == "follow":
            return [Completion(w) for w in ("all", "none", "on", "off") if w.startswith(prefix)]
        if subcommand == "priority":
            return [Completion("none")] if "none".startswith(prefix) else []
        if subcommand == "unit":
            return [
                Completion(w)
                for w in ("watch", "alias", "delete", "on", "off")
                if w.startswith(prefix)
            ]
        return []
