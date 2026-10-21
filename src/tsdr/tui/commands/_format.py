"""Rich markup helpers shared by all commands.

Conventions used across the command surface:
    bold cyan   device IDs, primary identifiers
    cyan        frequencies (Hz/kHz/MHz)
    yellow      sample rate, gain, dB values, bandwidth
    green       on/running, success markers, demod modes
    red         errors
    dim         labels, inactive items
    bold        table headers, primary names
"""

from collections.abc import Mapping

from tsdr.tui.markup import escape


def safe(msg: str) -> str:
    """Escape markup for Rich's and Textual's parsers alike. Use for every value our code didn't write: typed, read
    from a file, received, an exception's text, a path (Q158)."""
    return escape(msg)


def padded(text: str, width: int) -> str:
    """`text` escaped, padded to `width` by its own length (escaping lengthens it)."""
    return safe(text) + " " * max(0, width - len(text))


def success(msg: str) -> str:
    return f"[green]✓[/] {msg}"


def error(msg: str) -> str:
    return f"[red]Error:[/] {msg}"


def field(label: str, value: str) -> str:
    return f"[dim]{label}=[/]{value}"


def fields(items: Mapping[str, str]) -> str:
    return ", ".join(field(k, v) for k, v in items.items())


def device_id(did: str) -> str:
    return f"[bold cyan]{safe(did)}[/]"


def freq_mhz(hz: float, *, precision: int = 3, width: int = 0) -> str:
    text = f"{hz / 1e6:.{precision}f} MHz"
    return f"[cyan]{text:>{width}}[/]"


def format_rate(hz: float, *, precision: int = 2) -> tuple[str, str]:
    """Return (number, unit) for a sample rate, switching to ksps below 1 Msps."""
    if hz >= 1e6:
        return f"{hz / 1e6:.{precision}f}", "Msps"
    ksps = hz / 1e3
    if ksps == int(ksps):
        return f"{int(ksps)}", "ksps"
    return f"{ksps:.{precision}f}", "ksps"


def rate_sps(hz: float, *, precision: int = 2) -> str:
    value, unit = format_rate(hz, precision=precision)
    return f"[yellow]{value} {unit}[/]"


def db(value: float) -> str:
    return f"[yellow]{value:+.1f} dB[/]"


def header(title: str) -> str:
    return f"[bold]{title}[/]:"


_STATE_COLORS = {
    "on": "green",
    "running": "green",
    "off": "dim",
    "stopped": "dim",
    "error": "red",
}


def state(value: str) -> str:
    color = _STATE_COLORS.get(value.lower())
    if color is None:
        return value
    return f"[{color}]{value}[/]"
