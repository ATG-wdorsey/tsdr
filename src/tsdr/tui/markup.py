"""Text from outside the code (typed, read from a file, received, or an OS or library message) into markup (Q158).

The app has two markup parsers: Rich's (the console, the section panels, the decoder output) and Textual's (the status
line and the other `Static` widgets). Values not written by our code go in through `escape` (`tsdr.core.markup`); the
sinks that gather many sources parse through `to_text` / `to_content`, so a value that missed its escape shows as plain
text instead of ending the app.
"""

import logging
from typing import Any

from rich.errors import MarkupError as RichMarkupError
from rich.text import Text
from textual.content import Content
from textual.markup import MarkupError as TextualMarkupError

from tsdr.core.markup import ZERO_WIDTH_SPACE, escape

logger = logging.getLogger(__name__)

__all__ = ["ZERO_WIDTH_SPACE", "escape", "escape_forced", "to_content", "to_text"]

_logged: set[str] = set()


def escape_forced(text: str) -> str:
    """Escape Rich markup by replacing ``[`` with ``_``.

    `rich.markup.escape` mishandles some inputs containing unbalanced brackets,
    so we substitute instead of escaping. A trailing backslash would still escape
    the tag that follows: `escape` handles it (R65-4).
    """
    return escape(text.replace("[", "_"))


def _bad(sink: str, error: Exception) -> None:
    # once per sink: a panel redraws many times a second; never the text (it may hold names)
    if sink not in _logged:
        _logged.add(sink)
        logger.warning("markup_error sink=%s error=%s", sink, type(error).__name__)


def to_text(markup: str, sink: str, **kwargs: Any) -> Text:
    """Rich's parse of `markup` (no emoji codes: a name with ``:fire:`` shows as typed), or on a markup error the text
    as plain."""
    try:
        return Text.from_markup(markup, emoji=False, **kwargs)
    except RichMarkupError as e:
        _bad(sink, e)
        return Text(markup, **kwargs)


def to_content(markup: str, sink: str) -> Content:
    """Textual's parse of `markup`, or on a markup error the text as plain."""
    try:
        return Content.from_markup(markup)
    except TextualMarkupError as e:
        _bad(sink, e)
        return Content(markup)
