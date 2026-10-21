"""A RadioReference talkgroup export read into rows (DESIGN-M4b 7.1): the CSV (or TSV) a trunked system's page
downloads, with the columns Decimal, Hex, Alpha Tag, Mode, Description, Tag, Category. Pure: the console applies the rows
(`systems.SystemState.import_rows`).

- **Columns** are found by the header row, case and spaces ignored. `Decimal` (or `DEC`) is required; `Hex`, when present,
  must agree with it (a row where it doesn't is skipped); `Alpha Tag` becomes the name; `Description`, `Mode`, `Tag` and
  `Category` keep their names; any other column (`Subfleet`, `Priority`) is ignored.
- **A column missing from the file leaves that field as it is;** an empty cell clears it. `Mode` keeps its case (`DE`:
  fully encrypted, `De`: partly). Fields are cut at 255 characters; control characters (a newline or tab inside quotes,
  a C1 code from a cp1252 file read as Latin-1) become spaces, so a row stays one line (R58-6).
- **Not a CSV at all** (a cell over the csv module's limit: a binary file whose quote never closes) is NotImportable
  (R58-2: it used to escape the command and end the app).
- **Skipped:** a group that isn't a number from 1 to 65,535, or whose Hex disagrees. **A group repeated** in the file:
  the last row wins, and the reply says so.
- **Encoding (R44-7):** strict UTF-8, with or without a byte-order mark, else Latin-1. **Delimiter:** a tab in the header
  line means TSV, else CSV.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

from tsdr.radio.decoders.p25.systems import one_line

MAX_FIELD = 255
_COLUMNS = {
    "decimal": "group",
    "dec": "group",
    "hex": "hex",
    "alphatag": "name",
    "description": "description",
    "mode": "mode",
    "tag": "tag",
    "category": "category",
}


class NotImportable(ValueError):
    """The file can't be imported at all (no header, no Decimal column)."""


@dataclass
class Parsed:
    rows: list[dict[str, str | None]]  # each: "group" and the fields present
    fields: tuple[str, ...]  # the talkgroup fields the file has (of systems.IMPORTED)
    skipped: list[int] = field(default_factory=list)  # line numbers
    # groups given more than once (the last row kept)
    repeated: list[int] = field(default_factory=list)


def decode(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def parse(raw: bytes) -> Parsed:
    try:
        return _parse(decode(raw))
    except csv.Error as e:
        raise NotImportable(f"not a talkgroup export ({e})") from None


def _parse(text: str) -> Parsed:
    lines = text.splitlines()
    if not lines:
        raise NotImportable("the file is empty")
    delimiter = "\t" if "\t" in lines[0] else ","
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header = next(reader, [])
    where: dict[str, int] = {}
    for i, name in enumerate(header):
        key = _COLUMNS.get(name.replace(" ", "").replace("\ufeff", "").lower())
        if key is not None and key not in where:
            where[key] = i
    if "group" not in where:
        raise NotImportable("no Decimal column in its header")
    fields = tuple(f for f in ("name", "description", "mode", "tag", "category") if f in where)
    by_group: dict[int, dict[str, str | None]] = {}
    skipped: list[int] = []
    repeated: set[int] = set()
    for row in reader:
        line = reader.line_num
        if not any(cell.strip() for cell in row):
            continue  # a blank line
        try:
            group = int(row[where["group"]].strip())
        except ValueError, IndexError:
            skipped.append(line)
            continue
        if not 1 <= group <= 65_535:
            skipped.append(line)
            continue
        if "hex" in where:
            try:
                if int(row[where["hex"]].strip(), 16) != group:
                    skipped.append(line)
                    continue
            except ValueError, IndexError:
                skipped.append(line)
                continue
        out: dict[str, str | None] = {"group": str(group)}
        for f in fields:
            i = where[f]
            value = one_line(row[i]).strip() if i < len(row) else ""
            out[f] = value[:MAX_FIELD] or None
        if group in by_group:
            repeated.add(group)
        by_group[group] = out
    return Parsed(list(by_group.values()), fields, skipped, sorted(repeated))
