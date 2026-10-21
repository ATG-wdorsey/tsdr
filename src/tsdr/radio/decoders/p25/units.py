"""P25 unit IDs as text (DESIGN-M4b 9.3): `format_unit` is the one place a unit ID, or a unit's alias, becomes text, so
one switch, `TSDR_REDACT_UNIT_IDS=1`, masks every output at once: log fields, decoded texts, console replies, the panel,
the activity log and exceptions. Without it tsdr's own outputs are complete (the owner's rule)."""

from __future__ import annotations

import os
from collections.abc import Container

from tsdr.radio.decoders.p25 import systems

MASK = "<unit>"


def redacted() -> bool:
    return os.environ.get("TSDR_REDACT_UNIT_IDS") == "1"


def format_unit(system: tuple[int, int] | None, unit: int | None, *, named: bool = False) -> str:
    """`unit` as text: its ID in decimal; with `named`, its alias when the system's table has one. `<unit>` under the
    switch, an alias too. No unit: "none"."""
    if unit is None:
        return "none"
    if redacted():
        return MASK
    if named and system is not None:
        state = systems.get(*system)
        row = state.unit(unit) if state is not None else None
        if row is not None and row.alias:
            return row.alias
    return str(unit)


def format_alias(alias: str | None) -> str:
    """A unit's alias as text: "" for none; `<unit>` under the switch."""
    if not alias:
        return ""
    return MASK if redacted() else alias


# the words of `p25 unit ...` that are never a unit ID or an alias
# The `p25` command's own words: its subcommands, option names and choices, and the targets `all`/`none` (a suite test
# checks them against its parser). Under the switch every other word of a `p25` line may be a unit ID or an alias (R80-1)
P25_WORDS = frozenset(
    ("follow", "new", "rescan", "priority", "alias", "delete", "import", "talkgroups", "unit", "units", "fit", "db",
     "log", "watch", "on", "off", "all", "none", "-h", "--help", "--device", "--clear", "--system", "--follow",
     "--forget")
)  # fmt: skip


def mask_command(line: str, commands: Container[str] = ()) -> str:
    """A console line as it is logged or kept. Under the switch (9.3; R47-5, R80-1): a `p25` line keeps only the
    command's own words, every other word `<unit>`; a line whose first word isn't one of `commands` is masked whole
    (a unit ID or an alias typed where a command goes); another command's line as typed (none takes a unit ID). Without
    the switch, as typed."""
    if not redacted():
        return line
    words = line.split()
    if not words:
        return line
    if words[0] == "p25":
        return " ".join(["p25"] + [w if w in P25_WORDS else MASK for w in words[1:]])
    if commands and words[0] not in commands:
        return " ".join([MASK] * len(words))
    return line
