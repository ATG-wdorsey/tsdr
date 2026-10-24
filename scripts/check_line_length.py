#!/usr/bin/env python3
"""Check that no line of a text file is longer than 120 characters (a pre-commit hook: pre-commit passes the text
files, every tracked one with --all-files).

Exempt: the generated uv.lock, the recorded test data under tests/samples/ (its other files are checked), the two tables
of numbers below, a Markdown table's rows and a line that is a URL alone. ruff formats code to 100 characters, but a
line it can't split (a long string, a comment) can run past that: this covers code too.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt

MAX_LINE = 120

EXEMPT_FILES = {
    "uv.lock",
    "src/tsdr/radio/vocoder/ambe/_constants.py",
    "tests/decoders/_wsjt_ldpc_vectors.py",
}
SAMPLES = "tests/samples/"
# the recorded test data's kinds (IQ and audio recordings, vocoder frames, fixtures); anything else there is checked
SAMPLE_DATA = (
    ".zst",
    ".cu8",
    ".cf32",
    ".wav",
    ".mp3",
    ".npz",
    ".amb",
    ".imbe",
    ".json",
    ".html",
    ".csv",
    ".tsv",
)
MARKDOWN = (".md", ".markdown")

# a URL alone on its line: after list, quote or comment marks at most, within angle brackets; a scheme in any case
URL_ONLY_RE = re.compile(r"^\s*(?:(?:#+|[-*+>]|\d+[.)])\s+)*<?[A-Za-z][A-Za-z0-9+.-]*://\S+$")

# the bytes pre-commit's file identification takes for text in a file's first 1,024
TEXT_BYTES = (
    bytes([7, 8, 9, 10, 11, 12, 13, 27]) + bytes(range(0x20, 0x7F)) + bytes(range(0x80, 0x100))
)

_MARKDOWN = MarkdownIt("commonmark").enable("table")


def _exempt_file(path: str) -> bool:
    if path in EXEMPT_FILES:
        return True
    # the paths exact, as git's are; a file's kind by its suffix in any case (`.WAV`, `.JSON`)
    return path.startswith(SAMPLES) and path.lower().endswith(SAMPLE_DATA)


def _table_rows(text: str, lines: list[str]) -> set[int]:
    """The (0-based) numbers of the lines that are rows of a Markdown table, as a Markdown parser finds them; a table's
    delimiter row holds a `|`, as GitHub requires (else `a` over `---` is a heading there)."""
    rows: set[int] = set()
    for token in _MARKDOWN.parse(text):
        if token.type == "table_open" and token.map and "|" in lines[token.map[0] + 1]:
            rows.update(range(*token.map))
    return rows


def main(paths: list[str]) -> int:
    failures = 0
    for name in paths:
        path = Path(name).as_posix()
        if _exempt_file(path):
            continue
        data = Path(name).read_bytes()
        if data[:1024].translate(None, TEXT_BYTES):
            continue  # binary, as pre-commit judges it (for a run by hand: pre-commit passes text files only)
        # a byte that isn't UTF-8 counts as one character
        text = data.decode("utf-8-sig", errors="surrogateescape")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = text.split("\n")
        # Markdown by its suffix in any case (`README.MD`)
        rows = _table_rows(text, lines) if path.lower().endswith(MARKDOWN) else set()
        for index, line in enumerate(lines):
            if len(line) > MAX_LINE and index not in rows and not URL_ONLY_RE.match(line):
                print(f"{path}:{index + 1}: {len(line)} characters, more than {MAX_LINE}")
                failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
