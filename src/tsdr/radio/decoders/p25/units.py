"""P25 unit IDs as text (DESIGN-M4b 9.3): `format_unit` is the one place a unit ID, or a unit's alias, becomes text, so
one switch, `TSDR_REDACT_UNIT_IDS=1`, masks every output at once: log fields, decoded texts, console replies, the panel,
the activity log and exceptions. Without it tsdr's own outputs are complete (the owner's rule)."""

from __future__ import annotations

import os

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
_UNIT_WORDS = frozenset({"watch", "alias", "delete", "on", "off", "--clear"})


def mask_command(line: str) -> str:
    """A console line as it is logged or kept: under the switch, the unit IDs and aliases of `p25 unit ...` masked
    (R47-5); without it, as typed."""
    if not redacted():
        return line
    words = line.split()
    if len(words) < 3 or words[:2] != ["p25", "unit"]:
        return line
    out, device = words[:2], False
    for w in words[2:]:
        keep = w in _UNIT_WORDS or device or w == "--device"
        device = w == "--device"
        out.append(w if keep else MASK)
    return " ".join(out)
