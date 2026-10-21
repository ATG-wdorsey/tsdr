"""Q158: text our code didn't write, escaped for both of the UI's markup parsers (a raise there ends the app)."""

import random

import pytest
from rich.text import Text
from textual.content import Content

from tsdr.core.markup import ZERO_WIDTH_SPACE, escape

# Each broke a parser through the libraries' own escape (Rich's and Textual's are the same) or a plain `[` -> `\[`: an
# unclosed `[` Textual reads as a tag, a closing tag, backslashes before a `[` or at the end (where a tag of ours may
# follow; the two parsers read those backslashes differently).
FORMS = [
    'x[@= "',
    "EMS [/b]",
    "[/]",
    "[$accent]x",
    "[A]",
    "[_]",
    "a\\[/b]",
    "\\\\[/b]",
    "[[/b]]",
    "x\\",
    "C:\\dir\\",
]
TEMPLATES = ("{}", "[dim]{}[/dim]", "{}[dim]x[/dim]", "[b]{}[/b] [dim]x[/dim]")


def _shown(markup: str) -> tuple[str, str]:
    rich = Text.from_markup(markup, emoji=False).plain
    textual = Content.from_markup(markup).plain
    return rich.replace(ZERO_WIDTH_SPACE, ""), textual.replace(ZERO_WIDTH_SPACE, "")


def _expected(template: str, text: str) -> str:
    return (
        template.replace("[dim]", "")
        .replace("[/dim]", "")
        .replace("[b]", "")
        .replace("[/b]", "")
        .format(text)
    )


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("text", FORMS)
def test_shown_as_typed(text: str, template: str) -> None:
    expected = _expected(template, text)
    assert _shown(template.format(escape(text))) == (expected, expected)


def test_random_texts() -> None:
    rng = random.Random(158)
    alphabet = "[]/\\$@=#ab B_-.:' \""
    for _ in range(2000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12)))
        for template in TEMPLATES:
            expected = _expected(template, text)
            assert _shown(template.format(escape(text))) == (expected, expected), (text, template)
