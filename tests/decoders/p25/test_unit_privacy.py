"""9.3 (I27): under TSDR_REDACT_UNIT_IDS=1 no unit ID or alias typed to the console comes back in a reply or reaches the
command log or the history, the command mistyped included (R79-2: argparse's errors quote the words typed; R80-1: a
`p25` line keeps only the command's own words)."""

import argparse

import pytest

from tsdr.core.sdr.engine import SDREngine
from tsdr.core.sdr.exceptions import SDRException
from tsdr.radio.decoders.p25 import units
from tsdr.tui.commands.registry import COMMANDS, execute, mask_line
from tsdr.tui.commands.sdr import p25
from tsdr.tui.markup import to_text

PARSE_ERRORS = (
    "p25 unit 9876543 watch on",
    "p25 unit alias 9876543 -Bob",
    "p25 unit delete 9876543 --clear x",
    "p25 unit watch 9876543 on --foo",
    "p25 9876543 unit",
    "p25 --device rtl0 unit watch 9876543 on",
    "p25 units watch 9876543 on",
    "p25 units alias 9876543 Bob",
)
LOGGED = PARSE_ERRORS + (
    "p25 alias 9876543 Bob",
    "p25 delete 9876543",
    "p52 unit watch 9876543 on",
    "p25 unit watch --device 9876543 on",
    "9876543",
)


@pytest.mark.parametrize("line", PARSE_ERRORS)
def test_a_mistyped_unit_command_repeats_no_unit_id(monkeypatch, line):
    monkeypatch.setenv("TSDR_REDACT_UNIT_IDS", "1")
    reply = execute(line)
    assert reply.startswith("Error") and "9876543" not in reply and "Bob" not in reply


@pytest.mark.parametrize("line", LOGGED)
def test_a_line_is_kept_with_its_unit_ids_and_aliases_masked(monkeypatch, line):
    monkeypatch.setenv("TSDR_REDACT_UNIT_IDS", "1")
    logged = mask_line(line)
    assert "9876543" not in logged and "Bob" not in logged


def test_a_talkgroup_out_of_range_isnt_repeated_under_the_switch(monkeypatch):
    monkeypatch.setenv("TSDR_REDACT_UNIT_IDS", "1")
    with pytest.raises(SDRException) as e:
        p25._groups([9876543])
    assert "9876543" not in str(e.value)


def test_without_the_switch_the_reply_and_the_line_are_as_typed(monkeypatch):
    monkeypatch.delenv("TSDR_REDACT_UNIT_IDS", raising=False)
    assert "invalid choice: '9876543'" in execute("p25 unit 9876543 watch on")
    assert mask_line("p25 unit watch 9876543 on") == "p25 unit watch 9876543 on"


def test_the_kept_words_are_the_commands_own():
    words = {"all", "none"}  # targets the command reads itself
    stack = [COMMANDS["p25"]._build_parser()]
    while stack:
        parser = stack.pop()
        for action in parser._actions:
            words.update(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                words.update(action.choices)
                stack.extend(action.choices.values())
            elif action.choices:
                words.update(map(str, action.choices))
    assert words == units.P25_WORDS


def test_a_reply_repeating_a_word_typed_masks_it_under_the_switch(monkeypatch):
    # R80-1: whatever builds the reply (here an error naming the device typed), a typed word that isn't the command's own
    monkeypatch.setenv("TSDR_REDACT_UNIT_IDS", "1")

    def no_system(device_id):
        raise SDRException(f"No P25 decoder active on device '{device_id}'")

    monkeypatch.setattr(p25, "_system", no_system)
    reply = execute("p25 unit watch --device 9876543 on")
    assert "9876543" not in reply and "<unit>" in reply


@pytest.fixture
def engine():
    return SDREngine()  # no device: the commands answer without a radio


REPLIES = (
    "9876543",
    "Engine5",
    "p25 units --device Engine[5]",
    "p25 units --device=9876543",
    'p25 unit alias 9876543 "Engine 5" --foo',
)


@pytest.mark.parametrize("line", REPLIES)
def test_no_reply_shows_a_word_typed_that_may_be_a_unit(monkeypatch, engine, line):
    # R81-1: the reply to a line naming no command, and a `p25` reply escaped for markup (`[` -> `\[`), showed the word
    monkeypatch.setenv("TSDR_REDACT_UNIT_IDS", "1")
    reply = execute(line)
    shown = to_text(reply, "privacy").plain
    assert "9876543" not in shown and "Engine" not in shown
