# TSDR

This is a fork of [floens/tsdr](https://github.com/floens/tsdr) by floens, maintained by
[ATG-wdorsey](https://github.com/ATG-wdorsey). The current release is **0.6.0** (2026-12-25): what changed in each
release, and when, is in [CHANGELOG.md](CHANGELOG.md). The changes in 0.2.0 were also offered upstream
([floens/tsdr#2-#11](https://github.com/floens/tsdr/pulls)); their full descriptions are in [PRs.md](PRs.md).
Branch `main` holds the latest release; each release is also a tag (`v0.6.0`). Branch `master` mirrors upstream.

TSDR is a terminal user interface for software-defined radio. It provides a
real-time spectrum display, a waterfall, audio demodulation, and a set of
protocol decoders, all driven from the keyboard.

It is aimed at users who prefer keyboard-driven, terminal-based tools and value
simplicity. The terminal UI handles tuning and visualization, while the console
exposes the full feature set through commands. This makes TSDR usable both as an
interactive radio and as a general SDR toolkit.

> **Note:** TSDR is in heavy development. Interfaces and commands may change.

**How to use TSDR is in [the user's guide](MANUAL.md):** getting started, every feature, and a reference of the keys,
the console commands and the command-line options.

![TSDR following a P25 trunked system: the call log, talkgroups by name](docs/files/manual-p25-call-log.png)

![TSDR on the 20 m band in USB, with the bandplan overlay](docs/files/screenshot_20260604.png)

## Features

- **Project 25 (P25) Phase 1 trunked radio, with a memory:** a site's control channel decoded, its calls followed on a
  second channel with their IMBE voice, in a P25 panel with keys of its own; talkgroup names from RadioReference and
  your own aliases; the systems, sites, talkgroups and units heard, and every choice you make, kept across sessions; a
  priority talkgroup; an activity log of every call.
- Real-time spectrum and waterfall display, with optional high-frame-rate image
  rendering through the Kitty graphics protocol if your terminal supports it
  (recommended! see also the recommended terminals in the requirements section).
  A dB grid with labels, the squelch, hysteresis and trigger lines, a color key
  for the waterfall, and a C/N meter for the tuned channel.
- Audio demodulators: all you can expect. WFM (with stereo and RDS), NFM (CTCSS
  tones filtered out), AM, SSB (USB/LSB), CW (Morse).
- Protocol decoders: this list is always expanding. P25 Phase 1 (above), FLEX paging
  (2-FSK), ADS-B (1090 MHz Mode S), DAB+ (AAC), DMR (with AMBE+2; both
  timeslots, co-channel repeaters, radios in direct mode), TETRA (with ACELP),
  FT8/FT4 (WSJT-X), APRS (AFSK1200/AX.25), SSTV (Martin/Scottie/Robot; on NFM,
  SSB or AM audio, joined under way), NAVTEX, ACARS.
- Clean reception from real radios: decimation in stages keeps strong signals
  elsewhere in the capture off the tuned channel; zero-IF radios keep the LO
  beside the channel; the PlutoSDR's analog filter follows the sample rate;
  SoapySDR streams are read on a native thread, so pauses in Python can't drop
  radio samples, and the audio plays without gaps.
- Multiple devices and multiple independent processing pipelines per device. It
  also connects to remote devices, such as KiwiSDR and spyserver.
- Driven from the keyboard: type a frequency (`f`), pick a demodulator or a
  decoder (`d`, `D`), list the keys (`?`), pause (Space), jump between signals
  and memories (`[` / `]`); each mode keeps its own tuning step.
- A command console with history, tab-completion, and argparse-style help.
- Frequency memories, bandplan overlays, squelch, and IQ recording to FLAC at
  the radio's full rate.
- SEARCH for active channels within the captured band, with a voice squelch
  (VSQ) that skips transmissions without speech.
- Supported on Linux. It may also run on macOS and Windows, but they are untested and not supported.

### New in 0.6.0

The highlights; the details and the smaller changes are in [CHANGELOG.md](CHANGELOG.md).

- **P25 trunking remembers** (the user's guide: [P25 trunked radio](MANUAL.md#210-p25-trunked-radio) and
  [the P25 database](MANUAL.md#211-the-p25-database)):
  - talkgroup names from a RadioReference export (`p25 import`) and your own aliases (`r`, `p25 alias`);
  - the systems, sites, talkgroups and units heard, every choice, name and key learned, kept across sessions in
    `p25.sqlite3`; deleting what you no longer want (`Delete` in the panel, `p25 system delete`);
  - a priority talkgroup per system (`p`): its calls take the second channel at once;
  - sites from a CSV (each site's NAC, name, county and channels), and a helper that makes the CSVs from a
    RadioReference page saved as PDF (`tools/rr_page_to_csv.py`);
  - choosing a site (the panel's systems view, `p25 site`): the dial on its control channel, the capture centered on it;
    `c` and `p25 fit` hold as many of the site's channels as the rate allows;
  - the units heard, in a units view, with their aliases; an activity log of every call (`p25 log <file>`).
- **A user's guide**, [MANUAL.md](MANUAL.md).
- **Fixed:** zooming in free tuning no longer loses the dial; text with square brackets no longer closes TSDR; a save
  that fails leaves the saved file as it was, and a file TSDR can't read is set aside instead of written over.

### Known issues in 0.6.0

- FT8/FT4 decode nothing after a pause until the mode is picked again.
- ADS-B, DAB, DMR and TETRA decode nothing, without a warning, after the sample rate changes while they run.
- ACARS can close TSDR when it plays a recording made at 8 or 10 kS/s; FT8/FT4, WFM and TETRA fail on such a
  recording.
- P25: a short voice reply beside a much stronger P25 signal on a neighboring channel can lose much of its audio.
- P25: choosing a site never heard tunes the first control channel its import lists, which may be an alternate the
  site isn't using; once the site's broadcasts are heard, the control channel heard is used.
- The RadioReference page helper can misread a page: a site listed without frequencies takes the next site's (the
  helper lists the count that doesn't add up), a page with several system IDs is read under the first, a talkgroup
  description of four lines or more can lend lines to its neighbors, and a description wrapped after a `/` gets a space
  there.
- A/B back to a setting saved with demodulation off keeps the current mode, with that setting's bandwidth.
- On Windows the P25 database isn't used: P25 keeps its systems, talkgroups, names and choices in memory there, as
  with `--no-p25-db`, so they aren't kept across sessions (the activity log is still written).
- On Windows a named time zone for the clock (`time timezone UTC`) needs Python's time-zone data, which TSDR doesn't
  install: add `--with tzdata` to the `uv tool install` command. The system's local time works without it.

## Requirements

- Linux. TSDR may also run on macOS and Windows, but they are untested and not supported.
- Python 3.14 or newer.
- A supported SDR device, or a device to connect to over the internet.
- For recording, and for playing FLAC recordings: the system's libFLAC, which most Linux desktops already have (Debian
  and Ubuntu: `sudo apt install flac`, which brings your release's libFLAC; macOS: `brew install flac`).
- A modern, full-featured terminal emulator. [Ghostty](https://ghostty.org) is
  recommended on Linux and macOS for its broad protocol support. Image mode uses
  the Kitty graphics protocol, an open terminal protocol named after the terminal
  that introduced it and supported by others too; Ghostty and
  [Rio](https://rioterm.com/) render it best. On Windows, use Rio or a recent
  [Windows Terminal](https://github.com/microsoft/terminal) (Terminal Preview
  preferred), where only Rio supports the protocol.

Supported device types: `rtltcp`, `rtlsdr`, `spyserver`, `kiwisdr`, `soapy` (any
SoapySDR-compatible device), `iq-file`.

## Installation

TSDR is not published on PyPI. Install this fork directly from GitHub with
[uv](https://docs.astral.sh/uv/), either the latest release (`main`) or a given one (`@v0.6.0`):

```
uv tool install --from git+https://github.com/ATG-wdorsey/tsdr@main tsdr
```

The RTL-SDR USB support (the `rtlsdr` device type) requires the optional
`rtlsdr` extra:

```
uv tool install --from git+https://github.com/ATG-wdorsey/tsdr@main "tsdr[rtlsdr]"
```

To update, run the same command with `--reinstall`. The original project installs with
`git+https://github.com/floens/tsdr`.

### SoapySDR support

The `soapy` device type uses [SoapySDR](https://github.com/pothosware/SoapySDR),
which is not a pip package. Its Python bindings ship with the system C++
library, so it is installed through the OS package manager, along with the
driver module for the target hardware. TSDR then detects the system installation
automatically by probing the usual Homebrew and apt site-package locations, so
the isolated uv/pipx environment finds it without extra configuration.

On macOS, the Homebrew formula builds the Python bindings; driver modules come
from the Pothos tap:

```
brew install soapysdr
brew tap pothosware/homebrew-pothos
brew install soapyrtlsdr      # or soapyhackrf, soapyairspy, soapyremote, ...
```

On Debian/Ubuntu:

```
sudo apt install python3-soapysdr soapysdr-tools
sudo apt install soapysdr-module-rtlsdr   # or -hackrf, -airspy, -remote, ...
```

A distribution's Python bindings (`python3-soapysdr`) are built for the system's Python (3.12 on Ubuntu 24.04, 3.13 on
Debian 13), and TSDR's Python 3.14 can't load them: there, build SoapySDR's Python bindings from
[its source](https://github.com/pothosware/SoapySDR) for the Python uv installed TSDR with.

Run `soapy probe` in the console to enumerate the devices SoapySDR can see.

### Checking your terminal and configuration

After installing, run the built-in diagnostic to verify that your terminal and
environment support everything TSDR needs (notably the graphics protocol used by
image mode):

```
tsdr doctor
```

Use `tsdr doctor --check` for a non-interactive report that exits non-zero on
failure, or `tsdr doctor --json` for machine-readable output.

## Quick start

Start TSDR:

```
tsdr
```

Press `` ` `` (backtick) for the console, then add a radio, start it, tune and pick a mode:

```
add rtl0 --type rtlsdr
start rtl0
f 100.1M
demod wfm
```

Press `` ` `` again to give the keys back to the spectrum, and `?` to list them. The user's guide's
[Getting started](MANUAL.md#1-getting-started) goes on from here.

## Design

The architecture, goals, and non-goals are described in [DESIGN.md](DESIGN.md).
At a high level, a `core` layer owns all SDR logic (devices, workers, pipelines,
the event bus), and a `tui` layer renders it. It is written in Python so it is easy
to read, modify, and experiment with, with hot DSP paths accelerated by NumPy
and Numba.

## Development

From floens, the original author: Parts of TSDR were written with the help of LLMs. The development and porting of
complicated, digital decoders is aided with LLMs, building on top of the work of
many authors and programs in this space. This program is therefore licensed
under the GPL (as is most of my software).

## Acknowledgments

TSDR includes code derived from or inspired by several other projects. See
[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

## License

TSDR is licensed under the GNU General Public License, version 2 or later. See
[COPYING](COPYING). TSDR is by floens; this fork's changes are by their authors as the git log records.
