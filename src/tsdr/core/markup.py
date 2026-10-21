"""Escaping text our code didn't write (received, typed, read from a file, an OS or library message) for the UI's
markup: Rich's parser (the console, the panels, the decoder output) and Textual's (the status line, the tuner) alike
(Q158). Decoders escape what they put in `DecodedMessage(markup=True)` texts and `DemodStatus.description`."""

import re

# a backslash just before a '[', or at the end (before whatever markup follows)
_BEFORE_BRACKET = re.compile(r"\\(?=\[|$)")
ZERO_WIDTH_SPACE = "\u200b"


def escape(text: str) -> str:
    """Every ``[`` escaped as ``\\[``, and a backslash that would stand just before a ``[`` followed by a zero-width
    space.

    The two parsers read backslashes differently (Rich pairs them before a tag, Textual doesn't), so a text with a
    backslash next to a ``[`` has no escaped form both show as typed; with none there, both read ``\\[`` as ``[`` and
    any other backslash as itself. Rich's and Textual's own `escape` escape only a ``[`` that a ``]`` follows, and
    Textual's parser raises on some of the others (``x[@= "``). Cut a value before escaping it, never after.
    """
    return _BEFORE_BRACKET.sub("\\\\" + ZERO_WIDTH_SPACE, text).replace("[", "\\[")
