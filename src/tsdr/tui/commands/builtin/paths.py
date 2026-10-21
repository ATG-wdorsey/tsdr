from argparse import Namespace

from tsdr.core import storage
from tsdr.tui.commands._format import safe
from tsdr.tui.commands.base import Command, CommandParser


class PathsCommand(Command):
    @property
    def description(self) -> str:
        return "Show the user config directory and its contents"

    def configure(self, parser: CommandParser) -> None:
        pass

    def run(self, args: Namespace) -> str:
        cfg = storage.config_dir()
        lines = [f"Config directory: {cfg}"]
        if not cfg.exists():
            lines.append("  (does not exist yet)")
            return safe("\n".join(lines))  # paths and names: plain text

        try:
            entries = sorted(cfg.iterdir())
        except OSError as e:
            lines.append(f"  (error listing: {e})")
            return safe("\n".join(lines))  # paths and names: plain text

        if not entries:
            lines.append("  (empty)")
            return safe("\n".join(lines))  # paths and names: plain text

        for entry in entries:
            if entry.is_dir():
                try:
                    count = sum(1 for _ in entry.iterdir())
                    lines.append(f"  {entry.name}/ ({count} items)")
                except OSError:
                    lines.append(f"  {entry.name}/")
            else:
                try:
                    size = entry.stat().st_size
                    lines.append(f"  {entry.name} ({size:,} bytes)")
                except OSError:
                    lines.append(f"  {entry.name}")
        return safe("\n".join(lines))  # paths and names: plain text
