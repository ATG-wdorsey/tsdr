"""Q166: an error from a command's files or devices is the command's answer, not the end of the app."""

from __future__ import annotations

from argparse import Namespace

from tsdr.tui.commands.base import Command


class _Writes(Command):
    @property
    def description(self) -> str:
        return "writes a file"

    def run(self, args: Namespace) -> str:
        raise PermissionError(13, "Permission denied", "samples")


def test_an_os_error_is_shown() -> None:
    # `record start` from a working directory tsdr can't write ended the app (PermissionError).
    assert "Permission denied" in _Writes().execute([])
