"""A sites CSV read into each system's sites (DESIGN-M4c section 4): the documented format the RadioReference helper
writes (`tools/rr_page_to_csv`), or anyone by hand. Pure: the console applies the result
(`systems.SystemState.import_sites`).

- **Columns** are found by the header row, case and spaces ignored. Required: `wacn, sysid, rfss, site, nac, name,
  county, control_channels_mhz, voice_channels_mhz`; optional `system_name`; any other column is ignored (the helper
  writes spans and capture plans too).
- **Values:** WACN (below 2^20) and system ID (below 2^12) in hex as RadioReference shows them; RFSS and site decimal,
  0-255; the NAC hex, below 2^12; the channel lists MHz values separated by `;`, each 136 to 1,000 MHz (P25's bands)
  with at most 6 decimals (kept in Hz).
- **Required on every row:** WACN, system ID, RFSS, site, at least one control channel. **May be blank** (R84-2, the real
  data): the NAC (unknown), the name, the county, the voice channels, the system name. Names cut at 255 characters,
  control characters as spaces (as the talkgroup import's fields).
- **The system's name:** the rows of one system that name it must agree; a blank cell names nothing; no row naming it
  (or no `system_name` column) leaves it blank, which an import writes (R86-7).
- **Refused, nothing imported:** a row with a value out of range or missing, a site given twice, systems whose rows
  disagree on the name; the reply names the lines. Several systems in one file are each imported.
- **Encoding and delimiter:** as the talkgroup import (`rr_import.decode`; a tab in the header line means TSV).
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field

from tsdr.radio.decoders.p25.rr_import import MAX_FIELD, decode
from tsdr.radio.decoders.p25.systems import SiteImported, one_line

REQUIRED = (
    "wacn", "sysid", "rfss", "site", "nac", "name", "county", "control_channels_mhz", "voice_channels_mhz",
)  # fmt: skip
OPTIONAL = ("system_name",)
_MHZ = re.compile(r"[0-9]{1,4}(?:\.[0-9]{1,6})?")
_HEX = re.compile(r"[0-9A-Fa-f]{1,5}")
_DEC = re.compile(r"[0-9]{1,3}")
# P25's bands (the owner, 2026-10-22: as the Project 25 specifications have them): TIA-102.CAAB's transceivers operate
# at 1 GHz or less; the lowest band P25 equipment uses is VHF's, from 136 MHz (no P25 low band equipment found)
LOW_HZ, HIGH_HZ = 136_000_000, 1_000_000_000
_SHOWN = 10  # refused lines named in the reply


class NotImportable(ValueError):
    """The file can't be imported (a refused row, or not a sites CSV at all); nothing was imported."""


@dataclass
class SystemSites:
    name: str | None = None
    # (system ID, RFSS, site) -> (name, county, NAC, control Hz, voice Hz): `systems.SITE_IMPORTED`'s order
    sites: dict[tuple[int, int, int], SiteImported] = field(default_factory=dict)


def _header(text: str) -> tuple[list[str], str]:
    first = text.split("\n", 1)[0]
    delimiter = "\t" if "\t" in first else ","
    header = next(csv.reader(io.StringIO(first), delimiter=delimiter), [])
    return [h.replace(" ", "").replace("﻿", "").lower() for h in header], delimiter


# A sites CSV's own columns, which no talkgroup export has: a header with them is read as a sites CSV, so one missing
# another required column is refused naming it (R91-4)
_DISTINCT = frozenset({"wacn", "control_channels_mhz"})


def is_sites(raw: bytes) -> bool:
    """Whether the file's header is a sites CSV's (its own columns): `p25 import` tells the two kinds apart by it
    (DESIGN-M4c section 4)."""
    try:
        names, _ = _header(decode(raw))
    except csv.Error:
        return False
    return set(names) >= _DISTINCT


def _channels(text: str, what: str) -> tuple[int, ...]:
    out = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        if not _MHZ.fullmatch(part):
            raise ValueError(f"{what} {part!r} isn't MHz")
        whole, _, frac = part.partition(".")
        hz = int(whole) * 1_000_000 + int((frac + "000000")[:6])
        if not LOW_HZ <= hz <= HIGH_HZ:
            raise ValueError(f"{what} {part} MHz is outside P25's 136-1,000 MHz")
        out.append(hz)
    return tuple(out)


def _hex(text: str, what: str, below: int) -> int:
    if not _HEX.fullmatch(text) or int(text, 16) >= below:
        raise ValueError(f"{what} {text!r} isn't hex below {below:X}" if text else f"no {what}")
    return int(text, 16)


def _dec(text: str, what: str) -> int:
    if not _DEC.fullmatch(text) or int(text) > 255:
        raise ValueError(f"{what} {text!r} isn't 0-255" if text else f"no {what}")
    return int(text)


def _text(text: str) -> str | None:
    return one_line(text).strip()[:MAX_FIELD] or None


class _Cells:
    """A row's cells by column name ("" when the row is short)."""

    def __init__(self, row: list[str], where: dict[str, int]) -> None:
        self.row, self.where = row, where

    def __call__(self, column: str) -> str:
        i = self.where.get(column)
        return self.row[i].strip() if i is not None and i < len(self.row) else ""


def parse(raw: bytes) -> dict[tuple[int, int], SystemSites]:
    """Every system's sites in the file; NotImportable when any row is refused (nothing imported then)."""
    try:
        return _parse(decode(raw))
    except csv.Error as e:
        raise NotImportable(f"not a sites CSV ({e})") from None


def _parse(text: str) -> dict[tuple[int, int], SystemSites]:
    names, delimiter = _header(text)
    missing = [c for c in REQUIRED if c not in names]
    if missing:
        raise NotImportable(f"not a sites CSV (no {', '.join(missing)} column)")
    where = {c: names.index(c) for c in (*REQUIRED, *OPTIONAL) if c in names}
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    next(reader, None)
    out: dict[tuple[int, int], SystemSites] = {}
    lines: dict[tuple[int, int, int, int], int] = {}  # a site's key -> its first line
    named: dict[
        tuple[int, int], dict[str, int]
    ] = {}  # a system's names -> the first line giving each
    bad: list[str] = []
    for row in reader:
        line = reader.line_num
        if not any(c.strip() for c in row):
            continue  # a blank line
        cell = _Cells(row, where)
        try:
            wacn = _hex(cell("wacn"), "WACN", 1 << 20)
            sysid = _hex(cell("sysid"), "system ID", 1 << 12)
            rfss, site = _dec(cell("rfss"), "RFSS"), _dec(cell("site"), "site")
            nac = None if not cell("nac") else _hex(cell("nac"), "NAC", 1 << 12)
            control = _channels(cell("control_channels_mhz"), "control channel")
            voice = _channels(cell("voice_channels_mhz"), "voice channel")
            if not control:
                raise ValueError("no control channel")
        except ValueError as e:
            bad.append(f"line {line}: {e}")
            continue
        key = (wacn, sysid, rfss, site)
        if key in lines:
            bad.append(
                f"line {line}: site {rfss}-{site} of {wacn:05X}-{sysid:03X} is on line {lines[key]} too"
            )
            continue
        lines[key] = line
        system = out.setdefault((wacn, sysid), SystemSites())
        system.sites[(sysid, rfss, site)] = (
            _text(cell("name")),
            _text(cell("county")),
            nac,
            control,
            voice,
        )
        name = _text(cell("system_name"))
        if name is not None:
            named.setdefault((wacn, sysid), {}).setdefault(name, line)
    for system_key, given in named.items():
        if len(given) > 1:
            shown = "; ".join(f"{n!r} (line {first})" for n, first in given.items())
            bad.append(f"system {system_key[0]:05X}-{system_key[1]:03X} is named two ways: {shown}")
        else:
            out[system_key].name = next(iter(given))
    if bad:
        more = f"; {len(bad) - _SHOWN} more" if len(bad) > _SHOWN else ""
        raise NotImportable("; ".join(bad[:_SHOWN]) + more)
    if not out:
        raise NotImportable("no sites in it")
    return out
