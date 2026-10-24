# TSDR

This is a fork of [floens/tsdr](https://github.com/floens/tsdr) by floens, maintained by
[ATG-wdorsey](https://github.com/ATG-wdorsey). The current release is **0.5.0** (2026-10-23): what changed in each
release, and when, is in [CHANGELOG.md](CHANGELOG.md). The changes in 0.2.0 were also offered upstream
([floens/tsdr#2-#11](https://github.com/floens/tsdr/pulls)); their full descriptions are in [PRs.md](PRs.md).
Branch `main` holds the latest release; each release is also a tag (`v0.5.0`). Branch `master` mirrors upstream.

TSDR is a terminal user interface for software-defined radio. It provides a
real-time spectrum display, a waterfall, audio demodulation, and a set of
protocol decoders, all driven from the keyboard.

It is aimed at users who prefer keyboard-driven, terminal-based tools and value
simplicity. The terminal UI handles tuning and visualization, while the console
exposes the full feature set through commands. This makes TSDR usable both as an
interactive radio and as a general SDR toolkit.

> **Note:** TSDR is in heavy development. Interfaces and commands may change.

![TSDR following a P25 trunked system](docs/files/screenshot_20261023.png)

![TSDR on the 20 m band in USB, with the bandplan overlay](docs/files/screenshot_20260604.png)

## Features

- Real-time spectrum and waterfall display, with optional high-frame-rate image
  rendering through the Kitty graphics protocol if your terminal supports it
  (recommended! see also the recommended terminals in the requirements section).
  A dB grid with labels, the squelch, hysteresis and trigger lines, a color key
  for the waterfall, and a C/N meter for the tuned channel.
- Audio demodulators: all you can expect. WFM (with stereo and RDS), NFM (CTCSS
  tones filtered out), AM, SSB (USB/LSB), CW (Morse).
- Protocol decoders: this list is always expanding. Project 25 (P25) Phase 1
  (control channels, following trunked calls; voice with IMBE), FLEX paging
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
- Runs on Linux, macOS, and Windows.

### New in 0.5.0

The highlights; the details and the smaller changes are in [CHANGELOG.md](CHANGELOG.md).

- **P25 Phase 1** (`D 5`, `demod p25`), C4FM or CQPSK (simulcast), in a P25 panel:
  - **a trunking control channel** at the dial: the system and site, the adjacent sites, and the calls as they are
    granted (talkgroup, frequency and slot, encryption and emergency flags);
  - **voice** at the dial: IMBE speech with the call's talkgroup and talker; an encrypted call is muted, and a
    talkgroup's encryption is named (AES, DES, ADP...);
  - **trunked calls followed** from a site's control channel, on a second channel inside the capture while the control
    channel keeps decoding, one call at a time. The panel shows the active channels, the talkgroups and a call log;
    `Tab` gives it the keys to choose the talkgroups followed (also `p25 follow`), and `c` or `p25 fit` put the
    capture on the site's channels.
  - Phase 2 comes later.
- **The decoder panel** opens in the left column, where its rows fill the height (a saved layout keeps its place).
- **Fixed:** a mode chosen after demodulation was turned off starts at its own bandwidth (WFM came on at 12.5 kHz
  after NFM or P25).

### Known issues in 0.5.0

- FT8/FT4 decode nothing after a pause until the mode is picked again.
- ADS-B, DAB, DMR and TETRA decode nothing, without a warning, after the sample rate changes while they run.
- ACARS can close tsdr when it plays a recording made at 8 or 10 kS/s; FT8/FT4, WFM and TETRA fail on such a
  recording.
- P25: a short voice reply beside a much stronger P25 signal on a neighboring channel can lose much of its audio.
- P25: on a radio without a fixed list of sample rates (a Pluto, an RTL-SDR), `p25 fit` can set a rate beyond the
  radio's when the site's channels spread wider than it can capture (as when they span two bands).
- A/B back to a setting saved with demodulation off keeps the current mode, with that setting's bandwidth.
- `record --output` with a folder that doesn't exist yet records to a hidden `.flac` file in it.

## Requirements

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
[uv](https://docs.astral.sh/uv/), either the latest release (`main`) or a given one (`@v0.5.0`):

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

Run `soapy probe` in the console to enumerate the devices SoapySDR can see.

TSDR also sets the analog filter ahead of the radio's converter when the driver
leaves it wide. The Pluto's stays at 18 MHz whatever the sample rate, so a strong
signal a few MHz outside a 2 MS/s span overloads the converter from about -35 dBm
at gain 40 and aliases into the span. On the Pluto TSDR keeps the filter at 0.8 x
the sample rate; other drivers keep their own. `config --analog-filter` takes
`track`, `off` (the driver's own setting), `auto`, or a fixed width such as
`1.5M`, and `--analog-filter-fraction` sets the fraction. The Stats panel shows
the width the driver reports.

### Checking your terminal and configuration

After installing, run the built-in diagnostic to verify that your terminal and
environment support everything TSDR needs (notably the graphics protocol used by
image mode):

```
tsdr doctor
```

Use `tsdr doctor --check` for a non-interactive report that exits non-zero on
failure, or `tsdr doctor --json` for machine-readable output.

## Usage

Start the application:

```
tsdr
```

You can run commands automatically on startup with `--exec` (repeatable), for
example to add and start a device:

```
tsdr -e "add rtl0 --type rtltcp --host 192.168.1.10" -e "start rtl0"
```

Other entrypoint flags:

- `-e`, `--exec COMMAND`: run a console command on startup (may be repeated).
- `--headless`: run without the TUI; logs go to stdout and commands are read
  from stdin.
- `-v`, `--verbose`: enable debug logging.
- `--version`: print the version and exit.

### The console

Press `` ` `` (backtick) to focus the command console. The console behaves like
a shell:

- Type a command and press Enter to run it.
- Press `Tab` / `Shift+Tab` to cycle autocompletion (command names, device IDs,
  flag values).
- Use the arrow keys or `Ctrl+R` to browse and search history.
- Press `` ` `` or `Escape` to return focus to the spectrum.

### Discovering commands

Run `help` to list all commands with a one-line description of each. To see the
options for a single command, run it with no arguments or pass `-h`, which prints
its argparse usage and flags. For example:

```
help
demod -h
config -h
```

A typical session: add a device, start it, tune, and pick a demodulator.

```
add rtl0 --type rtlsdr
start rtl0
f 100.1M
demod wfm
```

Common commands include `add`, `remove`, `start`, `stop`, `list`, `use`, and
`config` (device management); `f` (tune), `demod` (select a demodulator or
decoder), `squelch`, `denoise`, and `audio` (audio); `search` (find active
channels); `memory` and `bandplan` (frequency presets); `record` (IQ capture); and `pipeline` (inspect or modify
processing stages). See `help` for the full list.

Broadcast FM (WFM) uses 50 µs de-emphasis, as most of the world does; in the Americas and South Korea, set 75 µs
with `config --deemphasis 75` (remembered).

`record` saves IQ to `samples/` as FLAC: 16-bit I and Q, with the true sample rate, frequency and gain as tags in the
file. `record for 10` records 10 s; `record start` and `record stop` record until stopped. It records the whole
capture, or with `--sr` (for example `--sr 25k`) the band centered on the dial. Recording needs the system's libFLAC
(Debian and Ubuntu: `sudo apt install flac`; macOS: `brew install flac`). `config --flac-level` sets the compression
from 0 to 8 (default 1, about a quarter of a core at 16 MS/s; remembered). A recording never replaces a file: a name
already taken gets `-2`, `-3`, ..., and the "recording finished" notice gives the name saved; `--output` names a file
or a folder (one that exists, or one ending in `/`, made if missing; `~` is your home folder). `add --type iq-file
--path <file>` plays a recording back, including the older `.cu8.zst` and `.cf32.zst` files.

### Keyboard controls

When the console is unfocused, the spectrum responds to the keyboard directly.

Tuning:

- `f`: type a frequency on the status line (`Frequency: `), with the console's
  line editing and its own history (`↑` / `↓`); Enter tunes, Escape leaves it.
  A bare number is MHz (`146.52`); `k`, `M` and `G` (either case) set the unit
  (`7074k`).
- `←` / `→`: tune down / up one step.
- `Shift+←` / `Shift+→`: tune one coarse step.
- `Alt+←` / `Ctrl+←`, `Alt+→` / `Ctrl+→`: tune one fine step.
- `[` / `]`: jump to the previous / next signal or memory within the captured
  band. A signal is what SEARCH would stop on: channels on the tuning-step grid
  at or above the squelch, taken once each at the strongest channel (without a
  demodulator, spectrum peaks). They stop at the band's edge, so in free
  tuning they never move the LO. While SEARCH runs they stay within its range
  and keep it running (see below).
- `s` / `S`: cycle the tuning step forward / backward through the steps that fit the mode,
  starting from auto (the mode's own step): NFM and the FM decoders 2.5, 5, 6.25, 10,
  12.5, 15, 20, 25, 50 and 100 kHz; USB/LSB and the decoders on them 10 Hz to 10 kHz; CW
  10 Hz to 5 kHz; AM 1 to 100 kHz (9 and 10 kHz for broadcast); WFM 50, 100 and 200 kHz.
  Each mode keeps its own step (5 kHz in NFM stays 5 kHz after a detour to USB),
  remembered across restarts; a mode you never set steps by auto (12.5 kHz for NFM,
  100 kHz for WFM).
- Click the spectrum to tune there. The click snaps to the mode's channel raster
  (12.5 kHz for NFM, 100 kHz for WFM), or to the tuning step when that is finer.
- `c`: toggle center / free tuning (center: hardware follows every dial move;
  free: DSP offset until the band edge; entering center recenters). While P25 runs, `c` centers the capture on
  the site's channels instead (see P25 below).
- `o` / `O`: put the LO below / above the dial while demodulating; the same key
  again removes the offset. Zero-IF radios (Pluto, HackRF, LimeSDR, USRP,
  bladeRF) keep the LO below the dial by default, one channel width away and at
  least 50 kHz, so their center spike and intermod products stay out of the
  channel. In center mode the spectrum is trimmed by twice the offset to keep
  the dial centered. `config --lo-offset` and `--lo-offset-size` set it from the
  console, and the Stats panel shows where the LO is.

Search (find activity within the captured band):

- `/`: start / stop SEARCH. It switches to free tuning and turns the squelch on,
  then puts the dial on the strongest channel whose power, averaged over 0.1 s,
  is above the trigger (channels on the tuning-step grid, within the captured
  band; the range is shaded on the spectrum). Its grid is never finer than 1 kHz, or than
  the FFT resolves: with the tuning step at 10 Hz it searches 1 kHz steps. Nor
  is it coarser than the channel, which would leave stations between grid
  points unseen: a 100 kHz step gives way to the mode's automatic step (12.5 kHz
  for NFM), and that mode's tuning step goes to auto. The squelch holds the channel:
  it opens at its line (`SQ`) and shuts only when the channel drops 3 dB under
  it (the `HY` line); SEARCH moves on only after the squelch has stayed shut for the hold time
  (2 s), so replies are heard, and between hits it stays on the last
  channel. `[` / `]` move it on to the previous / next signal within its range
  (skipping locked-out channels) without stopping it, so you can leave a channel
  before its hold ends; other tuning by hand, turning the squelch off (`Ctrl+U`)
  or stopping the radio stops it.
  For narrowband modes only (not WFM, DAB or ADS-B). Decoder modes such as DMR
  and APRS have no squelch; there SEARCH holds a channel on its level averaged
  over 0.15 s, which opens at the squelch line and closes 1 dB under it.
- `{` / `}`: put SEARCH's lower / upper edge at the dial (without edges it
  searches the whole captured band; an edge outside the band is ignored, and
  one on the wrong side of the other edge is refused).
- `x`: lock out the current channel for this session. SEARCH stops only on a
  signal's center (a channel stronger than its neighbors), so the edges of a
  locked-out signal, which a strong one pushes over the trigger 10-15 kHz
  away, are passed over too, while a station of its own beside it is not.
- `X`: lock out the current channel for good (a memory tagged `lockout`).
- `Ctrl+X`: unlock the current channel when it is locked out (deleting its
  lockout memory; `X` there makes it again), or else drop all session lockouts.
  While SEARCH runs, the tuner shows how many lockouts are in force (`2 L/O`).
- `v`: VSQ, the voice squelch, on / off while SEARCH runs (later runs keep
  it; `search --vsq` / `--no-vsq`). A detector listens for speech in each
  transmission SEARCH stops on, whether or not the denoiser is on; one without
  speech in its first 3 s (data, digital voice, tones, SSTV, a CW ID; a quiet
  carrier gets 5 s, for a late talker) is muted and the
  hold counts down (`VSQ` in place of `HOLD`), time to lock it out with `x`;
  then SEARCH moves on and leaves that channel until its signal drops. Speech
  reopens it. The meter's squelch reads `VSQ` while it runs; the Stats panel
  shows its verdict and the detector's last label.

`search on --low 144M --high 148M --threshold -60 --hold 2 --dwell 30` sets the
edges, the trigger (dBFS within the channel, as the squelch measures it;
by default the squelch itself, following it, so `u` / `U` set both), the
hold time and the most time on one
active channel (`--dwell 0`: unlimited, the default); `--full` forgets the
edges. `search` shows the settings, `search off` stops, `search lockout
[--permanent]` locks out the current channel, and `search unlock` drops this
session's lockouts.

Reception:

- `↑` / `↓`: adjust channel bandwidth.
- `Alt+↑` / `Ctrl+↑`, `Alt+↓` / `Ctrl+↓`: adjust channel bandwidth finely.
- `g` / `G`: decrease / increase RF gain.
- `Ctrl+G`: toggle AGC.
- `u` / `U`: lower / raise the squelch threshold 1 dB.
- `Ctrl+U`: disable squelch.
- `Shift+↑` / `Shift+↓`: decrease / increase volume.
- `n`: toggle RNNoise denoising (`DN` beside the volume). Audio from a digital
  codec (DMR, TETRA, DAB) is never denoised: it holds no receiver noise.
- `Space`: pause / resume the focused radio. Paused, the radio keeps streaming
  (resuming is instant, with none of a restart's delays) and tsdr drops what it
  reads: audio, spectrum and waterfall, decoders, SEARCH and recording all stop
  where they are (`PAUSED` in the tuner). SEARCH stays on, its hold frozen. Keys
  and clicks that operate the radio are ignored until Space resumes; the
  console, the panels and the display keys (`i`, `k`/`j`, `h`/`l`, `H`/`L`,
  `C`) still work. On a stopped radio Space starts it; `stop` stops it.
- `d` then a second key: switch demodulator (`w` WFM, `n` NFM, `a` AM,
  `u` USB, `l` LSB, `c` CW, `o` off).
- `D` then a second key: switch decoder (`a` ADS-B, `b` DAB, `c` ACARS, `d`
  DMR, `f` FLEX, `k` FSK, `n` NAVTEX, `p` APRS, `r` RTTY, `s` SSTV, `t` TETRA,
  `4` FT4, `5` P25, `8` FT8, `o` off). Both prompts show each choice's key in place,
  bright and in upper case, on a second line when the window is narrow; a key
  that is not a choice cancels. SSTV decodes the mode you are in instead of
  switching it: NFM for SSTV on 2 m (145.600), USB on HF or 144 MHz SSB; the
  bandwidth, squelch and audio stay yours, and the tuner reads `FM + SSTV`.
  With no audio mode on, it starts in NFM above 30 MHz and USB below. `D o`
  then turns off only the decoder, and `d` keeps it across NFM, USB, LSB and AM
  (in the console: `demod sstv`, `demod sstv off`, and `demod <mode>` keeps it).
- `t` / `T`: in DMR, cycle the timeslot heard: auto (the first call), TS1,
  TS2, or both at once (TS1 left, TS2 right); `T` goes the other way.
  `demod dmr --slot auto|1|2|both` sets it from the console.

Display:

- `i`: toggle image mode.
- `k` / `j`: zoom the spectrum in / out (mouse: `Shift+scroll`; plain scroll
  tunes, or pans the view in free mode when zoomed). In a panned view a zoom (also
  `config --span`) keeps the dial where it is on the screen while it is in view;
  the full band has no pan, so zooming out to it ends the pan.
- `C`: re-center a panned view on the dial.
- `h` / `l`: raise / lower the noise floor (spectrum dB minimum).
- `H` / `L`: raise / lower the ceiling (spectrum dB maximum).

The spectrum has a dB grid (every 10 dB, or 5 dB in a narrow window), labeled
in a column on the left; the waterfall's column is its color key, strongest at
the top. Each label is in the color a signal at that level takes on the
waterfall (gray for the noise floor's dark blues). With the squelch on, a dashed orange line (`SQ`) marks the squelch:
the squelch opens, and SEARCH stops on a channel, when the channel reaches it.
While SEARCH runs, a dimmer dashed line (`HY`) 3 dB below it over the search
range marks where the squelch shuts again (a held channel has to drop under
it), and a yellow line (`TR`) marks a trigger set by hand. The trace is power per FFT bin while the squelch measures the
whole channel, so the lines sit where noise at those levels shows: a squelch set
just above the noise floor is drawn just above it. A narrow carrier, all in
one bin, has to rise further above the line (about 14 dB for NFM at 10 MS/s)
to open the squelch.

Memories and panels:

- `m`: save a memory at the current frequency.
- `M`: edit the nearest memory.
- `Ctrl+M`: delete the nearest memory (press `y` to confirm).
- `1` to `9`: toggle the dockable panel mapped to that key.
- `?`: show / hide the list of keys (a panel, like the numbered ones).
- `Alt+1` to `Alt+9`: move the mapped panel to the next edge (left, bottom, right).
- `Ctrl+1` to `Ctrl+9`: recall a band-stack slot; `Ctrl+0`: swap the A/B band stack.
- `Tab`: give the decoder's panel the keys (the P25 panel: see below); `Tab` or `Escape` gives them back (`Escape`
  in the P25 systems view first goes back from a system's sites).

Recalling a memory, a band-stack slot or A/B applies all the settings stored with
it (mode, decoder, bandwidth, DMR timeslot, deviation), whatever the current mode.

When the console is focused:

- `` ` `` or `Escape`: return focus to the spectrum (`Escape` first dismisses
  an open autocomplete menu).
- `Tab` / `Shift+Tab`: open and cycle the autocomplete menu forward / backward.
- `↑` / `Ctrl+P`, `↓` / `Ctrl+N`: previous / next history entry.
- `Ctrl+R`: search history.
- `Ctrl+L`: clear the console.

When the P25 panel has the keys (`Tab`, or a click in the panel), its title, its top border and the status line
(`-- P25 --`) say so; its own keys apply and stray letters do nothing; volume, the console, `?` and the `Ctrl` keys
still work:

- `↑` / `↓` (or `k` / `j`), `PgUp` / `PgDn`, `Home` / `End`: move the cursor (a click on a row puts it there).
- `←` / `→`: switch the view: active channels, talkgroups, call log, units, systems.
- `Space` or `Enter`: follow the cursor row's talkgroup, or stop (a followed talkgroup's row is colored). In the units
  view: watch the unit, or stop. A watched unit's group calls are followed as if their talkgroup were (its own grants
  and voice name it as the talker); `a` and `n` leave watching alone, and the header counts the units watched.
- `a` / `n`: follow every talkgroup heard / none, and newly heard ones the same way (`y` confirms; the system is the
  one shown when you pressed `a` or `n`).
- `N`: whether newly heard talkgroups are followed.
- `e`: look again at the talkgroup's next encrypted call (the keys learned are kept).
- `p`: make the talkgroup the system's priority talkgroup (`p` on it again: none). Its calls take the second channel at
  once from another talkgroup's call, which is taken again when the channel frees if it's still on the air; a flagged
  call whose encryption isn't known yet waits its turn. It is followed, marked `P` in every view, and named in the
  header; turning it off, `n` and `Delete` clear it.
- `s`: sort the talkgroups by number or by last heard.
- `t`: the talkgroups heard on this NAC, or the whole system's (imported ones never heard included).
- `r`: name the talkgroup, or in the units view the unit (an alias, typed on the status line; empty removes it).
- `Delete`: forget the talkgroup or the unit (`y` confirms): its choice, name and what was learned of it; heard again,
  it starts afresh.

The systems view lists every system tsdr knows, by name (those without one after, by `<WACN>-<SYSID>`): its sites
heard and imported, talkgroups, units, NACs and when it was last heard; the system being decoded is colored. Its keys:

- `Enter`: open the system's sites (each site's RFSS-site, name, county, NAC, channels, bands, when last heard, and
  what this radio would hold at its sample rate as it is: `all`, `n of m` of its band's channels, or `fixed` on a
  radio whose capture can't move); `Enter` on a site chooses it, as `p25 site` does (the dial on its control channel,
  the capture centered on it). The site being decoded is colored.
- `Escape`: back from a system's sites to the systems (elsewhere it gives the keys back). The system open stays open
  while you look at the other views.
- `Delete`: delete the site (heard again, it comes back as heard; imported again, as imported), or the system with
  everything that is its, as `p25 system delete --yes` (`y` confirms; the question says how many sites, talkgroups and
  units go).
- `Space` and the talkgroup keys only list the view's keys there, so a stray key can't retune the radio.

The units view lists every unit heard on the system, this session's first: when it was last seen, the talkgroup it
last talked on, its transmissions, and on the cursor row the talkgroup it last affiliated to and its last site.

The panel's first line says what the dial is on (control, voice or data channel, with the control channel's
frequency); the call log shows each call's start time and outcome (the tags are explained in `?`); the active channels
show each channel's SNR. Starting P25 selects free tuning, so the capture stays on the site while the dial is on its
control channel. `c` then centers the capture on the site's channels (those heard, and its imported ones), at the sample
rate as it is: tsdr never changes the rate on its own. It holds as many of the control channel's band's channels as the
rate allows, the control channel always, with the LO at least 50 kHz from every one of them on a radio whose LO shows
in its capture (the Pluto+, a HackRF, a LimeSDR), and names those left outside. `p25 fit` raises the rate when the site
needs more, never lowers it: to the lowest of a radio's listed rates that holds the site (the Airspy: 2.5 or 10 MS/s),
or else to the next whole MS/s, never past the radio's maximum, set once with `config --max-sample-rate 16M` (a radio
without that setting isn't raised).

In the console: `p25 follow <TG>... on|off`, `p25 follow all|none`, `p25 new on|off`, `p25 priority <TG>|none`,
`p25 rescan <TG>... [--forget]`, `p25 alias <TG> <name>` (or `--clear`), `p25 delete <TG>...`, `p25 talkgroups`,
`p25 db`, `p25 unit watch <ID>... on|off`, `p25 unit alias <ID> <name>` (or `--clear`), `p25 unit delete <ID>...`,
`p25 units`, `p25 sites`, `p25 site`, `p25 system delete`, and `p25 fit`, which raises the rate as the site needs and
centers the capture on it.

**The activity log:** `p25 log <file>` writes a CSV row for every call as it ends (its radio, start, duration, system,
NAC, talkgroup and name, frequency, outcome, encryption, emergency, and the units heard talking); `p25 log off` stops
it, `p25 log` says where it goes. The file is yours: tsdr only appends to it (made again if deleted, readable by you
alone), and a write that fails stops the log and says so.

**Names from RadioReference:** `p25 import <file>` reads a talkgroup export of a trunked system (its Download menu: the
columns Decimal, Hex, Alpha Tag, Mode, Description, Tag, Category; CSV or TSV) into the system heard, or the one named
with `--system <WACN>-<SYSID>` (in hex, as RadioReference shows them). Its alpha tags name the talkgroups (an alias of
yours comes first), and its modes hint at encryption until the talkgroup's own calls show it (`ENC (RR)`, `mix (RR)`).
An import never removes a talkgroup; new ones follow the setting for newly heard ones, or `--follow on|off`.

**Sites from a CSV:** `p25 import <file>` also reads a sites CSV, told apart by its header: one row per site with the
columns `wacn, sysid, rfss, site, nac, name, county, control_channels_mhz, voice_channels_mhz` and, if you like,
`system_name` (WACN, system ID and NAC in hex as RadioReference shows them, RFSS and site in decimal, the channels in
MHz separated by `;`; a blank NAC, name, county or voice list is fine; other columns are ignored). A file with a bad row
is refused, naming its line, and nothing is imported. Importing a system's sites again replaces what its earlier import
gave (a site no longer in the file loses it) and keeps what was heard. The imported sites' NACs name their system in the
talkgroups view before its broadcasts do.

**From a RadioReference page:** save a trunked system's page from Firefox or Chrome as PDF (Print, Save to PDF or Save
as PDF; the page prints on A3 whatever paper is chosen), then run the helper in tsdr's repository, `python3
tools/rr_page_to_csv.py <page.pdf> <folder> [<prefix>]` (it needs `pdftotext`, from poppler-utils). It writes the
system's sites (with its name) and talkgroups as `<prefix>_sites.csv` and `<prefix>_talkgroups.csv` for `p25 import`,
and four files for you: the system, every site frequency, a capture plan per site and band, and the talkgroup
categories' notes. It reads the page by its layout, so a page it doesn't recognize is refused, saying so; check its
counts against the page: when something doesn't add up (a site's frequencies against the page's count) it lists it and
exits with status 1. The helper isn't part of tsdr's package: RadioReference's layout changes on its own schedule.

**Choosing a site, deleting a system:** `p25 sites [<system>]` lists a system's sites, heard and imported (the system
heard when none is named; a system by its name or `<WACN>-<SYSID>`). `p25 site <system> <site>` (the site by
`<RFSS>-<site>` or its number) puts the dial on the site's control channel (the one heard within the last 24 hours, else
the first imported, else the one heard longer ago) and centers the capture on the site as `c` does, at the rate as it
is. A site never heard is tuned to the first control channel its import lists, which may be an alternate the site isn't
using; tsdr doesn't search the others yet, but once the site's broadcasts are heard (on any of them), its control
channel is the one used. `p25 system delete <system>` says what deleting it would remove: its sites, talkgroups and
units, with their names and choices; with `--yes` it removes them, at once and from `p25.sqlite3` in one transaction.
The database opens when P25 is first turned on, so every `p25` command that uses it needs P25 on the device (`D 5`)
first. While it loads (about a second), the radios running P25 are paused (an IQ file's playback waits) and changes are
refused (try again once it's loaded); a script's commands (startup commands, `--headless` lines) wait for the load. A
system deleted while it is decoded closes its calls into the log, and comes back with the defaults once its broadcasts
name it again. A system named by a sites import shows its name in the panel's header.

**Kept across sessions:** the systems and sites heard and imported, every talkgroup's choice, names, what was learned of
its encryption, the NACs it was heard on and when, every unit heard (with your watch and aliases), in `p25.sqlite3` in
the configuration directory. Your changes are saved as
you make them, what the decoder hears every minute and when you leave P25 or exit. A second tsdr running at the same
time reads the file but doesn't change it, and says so; a file it can't read is left as it is, and P25 then keeps
everything in memory only (`p25 db` shows the state). `--no-p25-db` keeps it all in memory. Keep `p25.sqlite3` a plain
file in the configuration directory on a local disk: like any SQLite database, it isn't safe on a network file system
or under a second name (a link to it from another directory).

## Configuration and data

Logs and preferences are stored in a per-user directory managed by
[platformdirs](https://pypi.org/project/platformdirs/):

- Linux: `~/.config/tsdr` (or `$XDG_CONFIG_HOME/tsdr`)
- macOS: `~/Library/Application Support/tsdr`
- Windows: `%APPDATA%\tsdr`

The `paths` command prints the exact location and its contents. Some
configuration (such as the last device and demodulator) is persisted there and
restored on startup. Each start begins a new `tsdr.log` there and keeps the four
before it (`tsdr.log.1`, the last session, to `tsdr.log.4`).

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
