import logging
import math
import time
from argparse import Namespace
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

from tsdr.core.sdr.engine import get_engine
from tsdr.core.sdr.exceptions import SDRException
from tsdr.core.sdr.pipeline.stages.demodulator_stage import DemodulatorStage
from tsdr.radio.decoders.p25 import activity_log, rr_import, systems
from tsdr.radio.decoders.p25 import store as p25store
from tsdr.radio.decoders.p25.decoder import P25Decoder, rate_text
from tsdr.radio.decoders.p25.systems import NOT_UNITS_FROM, SystemState, is_unit
from tsdr.radio.decoders.p25.units import format_alias, format_unit, redacted
from tsdr.tui.commands._format import error, safe, success
from tsdr.tui.commands.base import Command, CommandExit, CommandParser, Completion
from tsdr.tui.commands.sdr._utils import device_id_completions, get_focused_device_id
from tsdr.tui.markup import escape
from tsdr.tui.widgets.p25_panel import ago

_ON_OFF = {"on": True, "off": False}
logger = logging.getLogger(__name__)

ALIAS_MAX = 64


def _decoder(device_id: str) -> P25Decoder:
    """The device's P25 decoder, or raise SDRException."""
    context = get_engine().get_device(device_id)
    for pipeline in context.pipelines.values():
        for stage in pipeline.stages:
            if isinstance(stage, DemodulatorStage) and isinstance(stage.demodulator, P25Decoder):
                return stage.demodulator
    raise SDRException(f"No P25 decoder active on device '{device_id}'")


_NO_SYSTEM = "tune to a P25 control channel first (its broadcasts name the system)"
_IMPORT_CHUNK = 1_000  # rows per op (R48-7)


def _system(device_id: str) -> tuple[int, int]:
    """The system the device's P25 decoder has confirmed, or raise SDRException (Table C row 13)."""
    system = _decoder(device_id)._system()
    if system is None:
        raise SDRException(f"No P25 system: {_NO_SYSTEM}")
    return system


def _change(
    system: tuple[int, int],
    op: Callable[[SystemState], object],
    done: str,
    result: Callable[[object], str] | None = None,
) -> str:
    """A user's change to `system` (DESIGN-M4b 6.3): applied now, or held while the database loads; the reply (`done`,
    or `result` of what the op returned) says which, and when the change won't be saved (read-only, failed)."""
    applied, out = systems.user(system, op)
    if not applied:
        return success(f"{done} (P25 database loading: applied when it's loaded)")
    return success(result(out) if result is not None else done) + _notice()


def _notice() -> str:
    """Once: why the user's changes aren't saved (the store's text escaped: it may hold a path or an OS error, R58-3)."""
    store = p25store.get()
    notice = store.notice() if store is not None else None
    return f" ({escape(notice)})" if notice else ""


def _groups(groups: list[int]) -> list[int]:
    """Talkgroup numbers as given, or raise SDRException for one outside 1-65,535 (3.3; R58-7)."""
    bad = [g for g in groups if not 1 <= g <= 65_535]
    if bad:
        # under the switch the numbers aren't repeated: one typed here may be a unit ID (9.3, R80-1)
        shown = "" if redacted() else f": {', '.join(map(str, bad))}"
        raise SDRException(f"Not a talkgroup{shown} (1 to 65535)")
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
    """A RadioReference talkgroup export into the system (DESIGN-M4b 7.1): its target captured before the file is
    read, chunks of 1,000 rows, each one op; an import never deletes."""
    heard = _decoder(device_id)._system()  # P25 mode must be on (R49-5)
    if system_text is not None:
        system = _parse_system(system_text)
    elif heard is not None:
        system = heard
    else:
        raise SDRException(f"No P25 system: {_NO_SYSTEM}, or name the system with --system")
    try:
        raw = Path(path).expanduser().read_bytes()
    except OSError as e:
        raise SDRException(f"Can't read {path}: {e.strerror}") from None
    try:
        parsed = rr_import.parse(raw)
    except rr_import.NotImportable as e:
        raise SDRException(f"Can't import {path}: {e}") from None
    on = None if follow is None else _ON_OFF[follow]
    new = updated = 0
    held = False
    for i in range(0, len(parsed.rows), _IMPORT_CHUNK):
        chunk = parsed.rows[i : i + _IMPORT_CHUNK]
        applied, counts = systems.user(
            system, partial(SystemState.import_rows, rows=chunk, fields=parsed.fields, follow=on)
        )
        if applied:
            n, u = cast(tuple[int, int], counts)
            new, updated = new + n, updated + u
        held = held or not applied
    parts = [f"{len(parsed.rows)} talkgroups"]
    if held:
        parts.append("P25 database loading: applied when it's loaded")
    else:
        parts.append(f"{new} new, {updated} updated")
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


def center_on_site(device_id: str) -> str:
    """`c` while P25 runs (the owner, 2026-10-20): the capture centered on the site's channels heard at its rate as it
    is, the control channel kept inside; `p25 fit` also raises the rate. The status line's text, or raise
    SDRException."""
    decoder = _decoder(device_id)
    rate = _movable(device_id)
    placed = decoder.center_for(rate)
    if placed is None:
        raise SDRException(_NO_SITE)
    low, high, center, need = placed
    get_engine().update_device_config(device_id, center_frequency=center, tuning_mode="free")
    site = f"{low / 1e6:.4f}-{high / 1e6:.4f}"
    # every channel heard inside, whether the LO could be kept clear or not
    if decoder.holds(low, high, center, rate):
        return f"P25: capture centered on the site ({site}): {center / 1e6:.4f} MHz"
    needs, capture = rate_text(need), f"{rate / 1e6:.1f}"
    # two decimals rather than "needs 2.6, the capture is 2.6" (review 57, R57-2)
    if needs == capture:
        needs, capture = f"{math.ceil(round(need / 1e4, 6)) / 100:.2f}", f"{rate / 1e6:.2f}"
    return (
        f"P25: capture at {center / 1e6:.4f} MHz, the control channel inside; the site ({site}) needs "
        f"{needs} MS/s, the capture is {capture}: channels at its edge stay outside (p25 fit)"
    )


def _fit(device_id: str) -> str:
    """The capture center and rate that hold the site's channels heard, the dial staying on its control channel: the
    rate raised only when the current one can't. When no rate the device has can, the control channel is kept inside,
    as `c` keeps it."""
    decoder = _decoder(device_id)
    fit = decoder.fit()
    if fit is None:
        raise SDRException(_NO_SITE)
    need = fit[3]
    rate = _movable(device_id)
    engine = get_engine()
    caps = engine.get_device(device_id).device.capabilities
    if rate < need:
        if caps.sample_rates:
            rates = sorted(caps.sample_rates)
            rate = next((r for r in rates if r >= need), rates[-1])
        else:
            rate = math.ceil(need / 500_000) * 500_000.0
    placed = decoder.center_for(rate)
    if placed is None:
        raise SDRException(_NO_SITE)
    low, high, center, need = placed
    engine.update_device_config(
        device_id, sample_rate=rate, center_frequency=center, tuning_mode="free"
    )
    held = "" if rate >= need else f" (it needs {rate_text(need)} MS/s: the edges stay out)"
    return success(
        f"Capture {center / 1e6:.4f} MHz, {rate / 1e6:.1f} MS/s: the site's channels heard, "
        f"{low / 1e6:.4f}-{high / 1e6:.4f} MHz{held}"
    )


class P25Command(Command):
    @property
    def description(self) -> str:
        return "P25 trunking: the talkgroups followed, their names, the database (also the P25 panel's keys, Tab)"

    def execute(self, argv: list[str]) -> str:
        """Under the switch (9.3): a parse error answered with the usage line only (argparse's errors quote the words
        typed: R79-2), and the command run here so that an OSError is logged by its type, never with the traceback whose
        text may name a file typed (R81-1). The registry masks the words typed in every reply (R80-1, R81-1)."""
        if not (redacted() and argv):
            return super().execute(argv)
        parser = self._build_parser()
        try:
            args = parser.parse_args(argv)
        except CommandExit as e:
            if e.status != 2:
                return safe(e.message)  # `--help`: the parser's own text
            known = self._sub.choices.get(argv[0])
            usage = (known or parser).format_usage().strip()
            return safe(
                f"Error: not a valid p25 command (the words aren't repeated: TSDR_REDACT_UNIT_IDS); {usage}"
            )
        try:
            return self.run(args)
        except (SDRException, ValueError) as e:
            return error(safe(str(e)))
        except OSError as e:
            logger.warning("command_os_error command=p25 error=%s", type(e).__name__)
            return error(safe(e.strerror or type(e).__name__))

    def configure(self, parser: CommandParser) -> None:
        sub = parser.add_subparsers(dest="subcommand")
        self._sub = sub  # the last parser built's subcommands (`execute`'s usage line)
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
        imp = sub.add_parser("import", help="import <file>: a RadioReference talkgroup CSV (names)")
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
            "fit", help="set the capture's center and rate to hold the site's channels heard"
        )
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
