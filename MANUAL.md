# TSDR User's Guide

This guide describes TSDR 0.6.0, a terminal user interface for software-defined radio. What changed in each release is
in [CHANGELOG.md](CHANGELOG.md); how to install TSDR is in the [README](README.md#installation).

TSDR is in heavy development: keys and commands may change between releases. This guide follows the release it ships
with.

## Contents

1. [Getting started](#1-getting-started)
   - [1.1 Start TSDR](#11-start-tsdr)
   - [1.2 The screen](#12-the-screen)
   - [1.3 Get around](#13-get-around)
   - [1.4 First uses](#14-first-uses)
2. [Using TSDR](#2-using-tsdr)
   - [2.1 Radios](#21-radios)
   - [2.2 Tuning](#22-tuning)
   - [2.3 The spectrum and the waterfall](#23-the-spectrum-and-the-waterfall)
   - [2.4 Listening](#24-listening)
   - [2.5 SEARCH and the voice squelch](#25-search-and-the-voice-squelch)
   - [2.6 Memories, the band stack and bandplans](#26-memories-the-band-stack-and-bandplans)
   - [2.7 Recording and playback](#27-recording-and-playback)
   - [2.8 Panels](#28-panels)
   - [2.9 Decoders](#29-decoders)
   - [2.10 P25 trunked radio](#210-p25-trunked-radio)
   - [2.11 The P25 database](#211-the-p25-database)
3. [Reference](#3-reference)
   - [3.1 Keys](#31-keys)
   - [3.2 Console commands](#32-console-commands)
   - [3.3 Command-line options](#33-command-line-options)
   - [3.4 Files](#34-files)
   - [3.5 The P25 panel](#35-the-p25-panel)
4. [Known issues](#4-known-issues)
5. [Glossary](#5-glossary)

## 1. Getting started

### 1.1 Start TSDR

After [installing](README.md#installation), check that your terminal supports what TSDR uses: the graphics protocol
of image mode, and the kitty keyboard protocol, without which a terminal can't send some keys (`Ctrl+0` to `Ctrl+9`,
`Ctrl+M`):

```
tsdr doctor
```

Then start TSDR:

```
tsdr
```

The first time, TSDR has no radio. Add one in the console: press `` ` `` (backtick), type the command and press Enter.
For an RTL-SDR on USB:

```
add rtl0 --type rtlsdr
start rtl0
```

`rtl0` is the name you give the radio; the commands that act on it take that name. TSDR keeps the radios you add, with
their settings: at the next start they are there again, stopped. Press Space to start the focused radio. Section
[2.1](#21-radios) lists the kinds of radio TSDR can use.

The command-line options you are likely to need first:

| Option | What it does |
|---|---|
| `-e COMMAND`, `--exec COMMAND` | Run a console command at startup; repeat it for several commands. |
| `--headless` | Run without the screen: the log goes to standard output, and commands are read from standard input. |
| `--no-p25-db` | Keep P25's talkgroups and choices in memory only (see [2.11](#211-the-p25-database)). |
| `-v`, `--verbose` | Log at the DEBUG level. |
| `--version` | Print the version and exit. |

For example, to add and start a radio on another computer running `rtl_tcp`:

```
tsdr -e "add rtl0 --type rtltcp --host 192.168.1.10" -e "start rtl0"
```

TSDR keeps the radio, so from the next start on, `tsdr -e "start rtl0"` is enough. The full list is in
[3.3](#33-command-line-options).

### 1.2 The screen

![TSDR on a broadcast FM station: the RDS panel left, Stats right](docs/files/manual-screen.png)

From the top:

- **The tuner.** In the middle, the dial's frequency in large digits: clicking the upper or lower half of a digit, or
  scrolling on it, steps that digit. The digits are dim while the radio is stopped, and yellow when its frequency can't
  be changed (a recording, or a SpyServer another client controls). On the left: the mode (its name, its modulation,
  and the decoder's state), the radio (sample rate, gain, volume) and the tuning state (the step, the band and its
  register; while SEARCH runs, its state and level; `PAUSED` while paused). On the right: the meter (the channel's C/N
  in dB with its recent history, and the squelch, `SQ` with a filled dot while it is open) and the clock (local time,
  time zone, UTC and the date).
- **The spectrum.** Its header gives the span, the resolution bandwidth and the dB range. Below it: the memories'
  labels (`▼name`), a strip showing the channel's bandwidth (and SEARCH's range), the trace with its dB grid and lines
  ([2.3](#23-the-spectrum-and-the-waterfall)), the bandplan's row and the frequency axis.
- **The waterfall**, the spectrum's recent past, from dark blue through purple, red, orange and yellow to white.
- **The panels**, docked at the left, right and bottom edges ([2.8](#28-panels)). The panel bar at the bottom lists
  them with their keys.
- **The status line**: the last message (warnings in red) and the prompts, such as `Frequency: `.
- **The console**: one line until you focus it with `` ` ``; it then opens with its history. Its prompt shows the
  focused radio's mode, name and frequency.

### 1.3 Get around

TSDR has two ways in: **keys** for what you change while you listen (the frequency, the mode, the gain, the squelch),
and the **console** for configuration and radio management (adding radios, sample rates, settings you set once).
Everything a key does also has a command.

Where your keys go depends on what has the focus:

- **The spectrum** (the normal state): the keys operate the focused radio. Section [3.1](#31-keys) lists them.
- **The console**: `` ` `` (backtick) gives it the keys, and `` ` `` again gives them back. `Escape` first closes an
  open autocomplete menu, then gives the keys back.
- **A decoder's panel** (the P25 panel): `Tab` gives it the keys for its own views and choices; `Tab` or `Escape` gives
  them back (in the systems view, `Escape` first goes back from a system's sites).

To find your way:

- `?` shows the list of keys in a panel, and hides it again; the `keys` command prints the same list in the console.
- `help` lists every command with a line on each, and `-h` after a command prints its usage and options: `demod -h`,
  `config -h`. (A command run without its arguments may act: `remove` alone removes the focused radio.)
- In the console, `Tab` and `Shift+Tab` complete command names, radio names and option values; `↑` and `↓` browse the
  history, and `Ctrl+R` searches it.

With several radios, `use <name>` chooses the focused one; the keys and most commands act on it, and a command's
`--device <name>` acts on another.

### 1.4 First uses

**Listen to an FM broadcast station**

1. Start your radio: Space, or `start rtl0` in the console.
2. Press `f`, type the frequency in MHz (`101.1`) and press Enter.
3. Press `d`, then `w`: wideband FM. A stereo station plays in stereo; if the RDS panel isn't showing, press `2` for
   it, with the station's name and text.
4. Set the volume with `Shift+↑` and `Shift+↓`.

In the Americas and South Korea, broadcast FM uses 75 µs de-emphasis: set it once with `config --deemphasis 75`
(TSDR remembers it).

**Listen to a narrowband FM channel with the squelch**

1. Press `f` and type the channel, for example `146.52`.
2. Press `d`, then `n`: narrowband FM. You hear the channel's noise.
3. Press `U` to turn the squelch on (it starts at -50 dBFS) and raise it 1 dB, or `u` to lower it, until the noise
   just goes quiet. The squelch's line (`SQ`) shows on the spectrum.
4. A transmission now opens the squelch; `Ctrl+U` turns the squelch off.

**Follow a P25 trunked system's talkgroups**

1. Tune to a site's control channel: `f`, then its frequency (from your local listings).
2. Press `D`, then `5`: P25. The decoder panel now shows the P25 panel: the system, the site and the calls as they
   are granted. If it isn't showing, press `2` (it shows and hides the decoder panel).
3. Press `c` to put the capture on the site's channels (see [2.10](#210-p25-trunked-radio) for what fits).
4. TSDR follows every talkgroup it hears, one call at a time, on a second channel while the control channel keeps
   decoding. To follow only some, press `Tab` to give the panel the keys, `→` to the talkgroups view, `n` (then `y`)
   to follow none, and Space on each talkgroup you want.
5. Press `Tab` to give the keys back.

## 2. Using TSDR

### 2.1 Radios

**Add a radio.** Use `add <name> --type <type>` and its options; the new radio becomes the focused one. TSDR keeps the
radios you add, with their settings, and restores them, stopped, at the next start.

| Type | What it is | Its options |
|---|---|---|
| `rtlsdr` | An RTL-SDR on USB (install TSDR with the `rtlsdr` extra) | `--serial`, `--device-index` |
| `rtltcp` | An RTL-SDR served over the network by `rtl_tcp` | `--host`, `--port` (1234) |
| `soapy` | Any radio with a SoapySDR driver: a Pluto, an Airspy, a HackRF, a LimeSDR... | `--driver`, `--serial`, `--antenna`, `--device-args`; a `--host` other than `localhost` uses SoapyRemote |
| `spyserver` | A SpyServer over the network | `--host`, `--port` (5555) |
| `kiwisdr` | A KiwiSDR over the network (HF) | `--host`, `--port` (8073), `--password`, `--user` |
| `iq-file` | A recording, played in a loop at its sample rate | `--path`, `--format cu8\|cf32` |
| `mock` | A test signal: a sine wave in noise | |

Every type takes `--frequency` (100 MHz by default; 10 MHz for a KiwiSDR), `--sample-rate` and `--buffer-samples` (the
samples per read). For the network types,
`--host` takes `host`, `host:port` or `sdr://host:port`, and `--network-buffer` the seconds of samples buffered against
the network's jitter (0.5 by default).

```
add airspy --type soapy --driver airspy --sample-rate 10M
add kiwi --type kiwisdr --host kiwi.example.org
add rec --type iq-file --path ~/captures/site.flac --frequency 855.9M
```

**Manage radios.** `start` and `stop` start and stop a radio, `remove` removes it; without a name they act on the
focused radio. `use <name>` chooses the focused radio, and `list` lists them all, the focused one marked `*`. Space
starts a stopped radio and pauses a running one ([2.4](#24-listening)).

**Change a radio's settings.** Use `config`, for example `config --sample-rate 2.4M`, `config --gain 30`, `config
--bias-t on` (to power an antenna amplifier through the cable on an RTL-SDR, an Airspy or a HackRF), `config --fft-size
8192`, `config --fps 30` (the screen's update rate). For a network radio, `config --host <host> --port <port>`
reconnects it to another server. `config show` lists the focused radio's settings.

**Find SoapySDR radios.** `soapy probe` lists the radios SoapySDR can see, with their drivers (`--driver` narrows the
list, `--remote <host>` asks a SoapyRemote server). Installing SoapySDR and a driver is in the
[README](README.md#soapysdr-support).

**Set the analog filter.** On SoapySDR radios, TSDR also sets the analog filter ahead of the radio's converter when the
driver leaves it wide.
The Pluto's stays at 18 MHz whatever the sample rate, so a strong signal a few MHz outside a 2 MS/s span overloads the
converter from about -35 dBm at gain 40 and aliases into the span. On the Pluto TSDR keeps the filter at 0.8 times the
sample rate; other drivers keep their own. `config --analog-filter` takes `track`, `off` (the driver's own setting),
`auto`, or a fixed width such as `1.5M`, and `--analog-filter-fraction` sets the fraction. The Stats panel shows the
width the driver reports.

**Play recordings.** Recordings play as radios of the `iq-file` type: TSDR's FLAC recordings, raw `.cu8`, `.cf32`,
`.raw` and `.iq` files, and those raw files compressed with zstd (`.cu8.zst`, `.cf32.zst`). The sample rate comes from
`--sample-rate`, else the recording's tags, else an `sr=` in its name. Its frequency is not read from the file: give
`--frequency` the frequency it was recorded at (the `freq=` in the name TSDR gives a recording, or its
`TSDR_CENTER_FREQUENCY` tag, in Hz), or it plays as if centered on 100 MHz. A recording's frequency can't be changed,
so TSDR tunes freely within it.

**Use network radios.** A SpyServer gives one client control at a time; another client is "locked": TSDR then tunes
within the controlling client's capture, without a gain control (the tuner shows the gain as `locked`, and the digits
turn yellow). A KiwiSDR delivers a narrow band of samples (about 12 kHz) and its own waterfall, which TSDR's spectrum
shows.

**Find a public receiver.** `directory show` opens the Directory panel (`5`, at the bottom), which lists the public
SpyServer and KiwiSDR receivers, the usable ones first. Click a row for its details; its buttons add it (which stops
your other running radios), make it a favorite, flag it as dead, or add a note to a favorite; type in the filter bar to
narrow the list. In the console:

```
directory list --band 14.2M --free --near 52.1,5.2
directory add <name or host>
```

`directory list` takes `--source spyserver|kiwisdr`, `--online`, `--free`, `--band <frequency>`, `--near <lat>,<lon>`
and `--limit <n>`. `directory favorite`, `flag` and `note` do what the panel's buttons do (`unfavorite` and `unflag`
undo them), `directory remove` stops and removes a receiver added from it, `directory ping` checks whether one
answers, `directory favorites` lists your favorites, and `directory refresh` fetches the lists again.

### 2.2 Tuning

The **dial** is the frequency you listen to. TSDR moves the radio's capture (its center frequency) as the dial needs:

- **Center tuning** (the default) retunes the radio on every dial move, so the dial stays in the middle of the
  spectrum.
- **Free tuning** moves the dial within the captured band and retunes the radio only when the dial reaches the band's
  edge.

`c` switches between them (entering center tuning recenters at once); `config --tuning center|free` sets it from the
console. While P25 runs, `c` instead centers the capture on the P25 site's channels ([2.10](#210-p25-trunked-radio)).

**Tune by frequency.** Press `f` and type the frequency on the status line (`Frequency: `). A bare number is in MHz
(`146.52`); `k`, `M` and `G`, in either case, set the unit (`7074k`). Enter tunes, Escape leaves the prompt, and `↑` /
`↓` browse the frequencies you typed before. In the console, `f 100.1M` does the same.

**Tune by step.** `←` and `→` tune one step down or up; `Shift+←` / `Shift+→` one coarse step; `Alt+←` / `Alt+→`
(or `Ctrl+←` / `Ctrl+→`) one fine step. `s` and `S` cycle the step through those that fit the mode, starting from
*auto*, the mode's own step:

| Mode | Steps |
|---|---|
| NFM, APRS, DMR, FLEX, P25, TETRA | 2.5, 5, 6.25, 10, 12.5, 15, 20, 25, 50 and 100 kHz (auto: 12.5 kHz) |
| USB, LSB, FT8, FT4, RTTY, NAVTEX, FSK | 10, 50, 100 and 500 Hz, 1, 2.5, 5 and 10 kHz |
| CW | 10, 50, 100 and 500 Hz, 1 and 5 kHz |
| AM | 1, 5, 9, 10, 25, 50 and 100 kHz (9 and 10 kHz for broadcast) |
| ACARS | 5, 25 and 100 kHz |
| WFM | 50, 100 and 200 kHz (auto: 100 kHz) |
| Others (ADS-B, DAB, no mode) | 10 Hz, 100 Hz, 1, 5, 12.5, 25 and 100 kHz, 1 MHz |

Each mode keeps its own step, across restarts too: 5 kHz in NFM stays 5 kHz after a detour to USB.

**Tune with the mouse.** Click the spectrum to tune there: the click snaps to the mode's channel raster (12.5 kHz for
NFM, 100 kHz for WFM), or to the tuning step when that is finer. Scrolling over the spectrum tunes too (in free tuning,
when zoomed in, it pans the view).

**Jump between signals.** `[` and `]` jump to the previous or next signal or memory within the captured band. A signal
is what SEARCH would stop on ([2.5](#25-search-and-the-voice-squelch)): a channel on the tuning step's grid at or above
the squelch, taken once at its strongest channel (without a demodulator, a spectrum peak). The jumps stop at the band's
edge, so in free tuning they never retune the radio.

**Keep the LO out of the channel.** Zero-IF radios (the Pluto, HackRF, LimeSDR, USRP, bladeRF) show their local
oscillator (LO) as a spike in the middle of the capture, with intermodulation products around it. While you demodulate,
TSDR keeps the LO beside the dial on such radios: below it by default, one channel width away and at least 50 kHz. `o`
puts the LO below the dial and `O` above it; the same key again removes the offset. `config --lo-offset
auto|below|above|off` and `config --lo-offset-size 50k` set it from the console, and the Stats panel shows where the LO
is. In center tuning, the spectrum is trimmed by twice the offset to keep the dial in the middle.

### 2.3 The spectrum and the waterfall

The spectrum shows the power across the captured band, with the waterfall below it showing the recent past.

**Zoom and pan.** `k` and `j` narrow and widen the span (with the mouse: `Shift+scroll`); `config --span 200k` sets it,
`config --span full` shows the whole band. In free tuning, a zoomed view can be panned (scrolling over it, or `config
--view 7.1M`); `C` re-centers a panned view on the dial. A zoom keeps the dial where it is on the screen while it is in
view; zooming out to the full band ends the pan.

**Set the dB range.** `h` and `l` raise and lower the floor (the spectrum's lowest dB), `H` and `L` the ceiling (its
highest).

**Read the grid.** The spectrum has a dB grid, every 10 dB (every 5 dB in a narrow window), labeled in a column on the
left. The waterfall's column is its color key, strongest at the top; each label is in the color a signal at that level
takes on the waterfall (gray for the noise floor's dark blues).

**Read the lines.** With the squelch on, a dashed orange line (`SQ`) marks the squelch: the squelch opens, and SEARCH
stops on a channel, when the channel reaches it. While SEARCH runs, a dimmer dashed line (`HY`) 3 dB below it marks
where the squelch shuts again, and a yellow line (`TR`) marks a trigger you set by hand. The trace is the power in each
FFT bin, while the squelch measures the whole channel; the lines sit where noise at those levels shows, so a squelch set
just above the noise floor is drawn just above it. A narrow carrier, all in one bin, has to rise further above the line
(about 14 dB for NFM at 10 MS/s) to open the squelch.

**Use image mode.** `i` switches to image mode: the spectrum and the waterfall drawn as images at a high frame rate,
through the Kitty graphics protocol. It needs a terminal that supports the protocol (`tsdr doctor` checks); the
[README's requirements](README.md#requirements) name some.

**Measure the signal.** The tuner's meter shows the tuned channel's C/N: its power over the noise in its bandwidth,
with the noise taken from the band's floor, so neighboring signals don't count as noise.

### 2.4 Listening

**Choose a mode.** Press `d`, then a second key: `w` WFM, `n` NFM, `a` AM, `u` USB, `l` LSB, `c` CW, `o` off. The prompt
shows each choice's key, bright and in upper case; a key that isn't a choice cancels. In the console: `demod nfm`,
`demod off`.

| Mode | What it is |
|---|---|
| WFM | Broadcast FM, with stereo and RDS. |
| NFM | Narrowband FM; CTCSS tones are filtered out of the audio. `demod nfm --deviation 2.5k` overrides the deviation. |
| AM | Amplitude modulation, with its own AGC. |
| USB, LSB | Single sideband, upper and lower. |
| CW | Morse code, with a beat tone; the Morse is also decoded to text. |

**Set the bandwidth.** `↑` and `↓` widen and narrow the channel; `Alt+↑` / `Alt+↓` (or `Ctrl+↑` / `Ctrl+↓`) do it in
finer steps. A mode starts at its own bandwidth.

**Set the gain.** `g` and `G` lower and raise the RF gain (which turns AGC off); `Ctrl+G` turns TSDR's AGC on or off
(`config --agc on|off`). `config --gain 30` sets the gain, and `config --hw-agc on` uses the radio's own AGC where it
has one, turning TSDR's off. `config --bandwidth 12.5k` sets the channel's bandwidth.

**Use the squelch.** The squelch mutes the audio while the channel is weaker than its threshold. `u` and `U` lower
and raise the threshold by 1 dB, and turn the squelch on; `Ctrl+U` turns it off. `squelch on --threshold -60 --hang
200` sets it from the console (the threshold in dBFS within the channel, the hang time in milliseconds).

**Set the volume and the denoiser.** `Shift+↑` and `Shift+↓` set the volume. `n` turns RNNoise denoising on and off
(`DN` beside the volume): it takes noise off speech, and it removes data, tones and digital voice too, so turn it off
for those. Audio from a digital codec (DMR, TETRA, DAB) is never denoised.

**Set the broadcast FM de-emphasis.** WFM uses 50 µs de-emphasis, as most of the world does; in the Americas and South
Korea, set 75 µs with `config --deemphasis 75` (remembered).

**Pause the radio.** Space pauses the focused radio and resumes it. Paused, the radio keeps streaming, so resuming is
instant, and TSDR drops what it reads: the audio, the spectrum, the decoders, SEARCH and recording stop where they are
(`PAUSED` in the tuner). Keys and clicks that operate the radio are ignored until you resume; the console, the panel
keys (`1` to `9`, `Alt+1` to `Alt+9`, `?`) and the display keys (`i`, `k`/`j`, `h`/`l`, `H`/`L`, `C`) still work, but
not `Tab`. On a stopped radio Space starts it; `stop` stops it.

**Choose the audio device.** `audio device list` lists the sound devices, `audio device set <name>` chooses one (a
part of its name is enough; `default` for the system's).

### 2.5 SEARCH and the voice squelch

SEARCH finds activity within the captured band and puts the dial on it. It needs a running radio and a mode chosen
first, and it works in the narrowband modes (not WFM, DAB or ADS-B); a KiwiSDR, which sends a finished spectrum, can't
be searched.

**Start and stop.** `/` starts SEARCH and stops it. Starting it selects free tuning and turns the squelch on; then it
puts the dial on the strongest channel whose power, averaged over 0.1 s, is above the trigger. It searches the channels
on the tuning step's grid within the captured band, and shades its range on the spectrum. The grid is never finer than 1
kHz (or than the FFT resolves) and never coarser than the channel: with a 100 kHz step in NFM it searches on the mode's
own 12.5 kHz (the tuner shows the step as `grid` while SEARCH runs), and your step is back when it stops.

**Hold a channel.** The squelch holds the channel: it opens at its line (`SQ`) and shuts only when the channel drops 3
dB under it (`HY`). SEARCH moves on once the squelch has stayed shut for the hold time (2 s), so replies are heard;
between hits it stays on the last channel. `[` and `]` move it on to the previous or next signal within its range
without stopping it. Any other tuning by hand, turning the squelch off (`Ctrl+U`) or stopping the radio stops SEARCH.

Decoder modes such as DMR and APRS have no squelch: there SEARCH holds a channel on its level averaged over 0.15 s,
which opens at the squelch line and closes 1 dB under it.

**Set the range.** `{` and `}` put SEARCH's lower and upper edge at the dial. Without edges it searches the whole
captured band; an edge outside the band is ignored (refused when typed in the console), and one on the wrong side of
the other is refused.

**Lock out a channel.**

- `x` locks out the current channel for this session. SEARCH stops only on a signal's center, so the edges of a strong
  locked-out signal are passed over too, while a station of its own beside it is not.
- `X` locks it out for good: a memory tagged `lockout`.
- `Ctrl+X` unlocks the current channel when it is locked out (deleting its lockout memory), or else drops all of this
  session's lockouts.

While SEARCH runs, the tuner shows how many lockouts are in force (`2 L/O`).

**Skip transmissions without speech (VSQ).** `v` turns the voice squelch on and off while SEARCH runs (later runs in
this session keep the setting). The meter's squelch then reads `VSQ`. A detector listens for speech in each transmission
SEARCH stops on; one without speech in its first 3 s (data, digital voice, tones, SSTV, a CW identification; a quiet
carrier gets 5 s, for a late talker) is muted, and the hold counts down (`VSQ` in place of `HOLD`): time to lock it out
with `x`. SEARCH then moves on and leaves that channel until its signal drops; speech reopens it. The Stats panel shows
the verdict.

**From the console.** For example:

```
search on --low 146M --high 147M --threshold -45 --hold 2 --dwell 30
```

sets the edges (both within the captured band), the trigger (dBFS within the channel, as the squelch measures it; it
must be above the squelch, which holds the channel; by default the squelch itself, so `u` / `U` move both), the hold
time, and the most time on one active channel (`--dwell 0`, the default, is unlimited). `--full` forgets the edges,
`--vsq` and `--no-vsq` set the voice squelch. `search` alone shows the settings, `search off` stops, `search lockout
[--permanent]` locks out the current channel and `search unlock` drops this session's lockouts.

### 2.6 Memories, the band stack and bandplans

**Save a memory.** `m` saves a memory at the dial at once, with the mode and bandwidth. It is named after what the
decoder shows (a station's RDS name) or the bandplan's band at the dial, else after its frequency, with the mode at
the end; the status
line gives the name and the memory's ID. Memories show on the spectrum as `▼name`, in the memory's color (by default
its mode's).

**Change and delete memories.** `M` renames the nearest memory (within a channel width) on its label: type the name and
press Enter, or Escape to leave it. `Ctrl+M` deletes the nearest memory (`y` within 2 s confirms). The Memories panel
(`6`) lists them all, with a filter, and buttons to recall, rename or remove each.

**Recall a memory.** Click its label on the spectrum, use the Memories panel, or `memory recall <id>`; `[` and `]` stop
on memories too. Recalling a memory applies everything stored with it (mode, decoder, bandwidth, DMR timeslot,
deviation), whatever the current mode.

**From the console**, `memory add` also sets tags and a color:

```
memory add 146.52M "2 m calling" --mode NFM --bw 12.5k --tags simplex,local --color #ff8800
memory list --tag simplex
memory remove <id>
```

`memory tags` lists the tags in use. Memories tagged `lockout` are SEARCH's lasting lockouts
([2.5](#25-search-and-the-voice-squelch)).

**The band stack.** `Ctrl+1` to `Ctrl+9` choose a band: 160 m, 80 m, 40 m, 30/20 m, 17/15 m, 12/10 m, 6 m, 2 m and
70 cm. Each band has three registers, each holding a frequency, a mode (with its decoder and settings) and a bandwidth;
pressing the band's key again moves to its next register. While you are in a band, every change of frequency, mode or
bandwidth is saved to its current register, so a band brings you back where you left it. An empty register starts in
the middle of the band, in the current mode (AM if none). The tuner shows the band and the register (`2/3 reg`). The
bands are kept in `band_stack.toml` in the configuration directory ([3.4](#34-files)).

**A/B.** `Ctrl+0` swaps the current frequency, mode and bandwidth with the previous ones. TSDR keeps the previous ones
before a `[` or `]` jump, a band key, a click on the spectrum and a memory recall (not before a frequency typed at
`f`).

**Bandplans.** A bandplan draws the bands as a row of colored blocks, each with its name, under the spectrum; a
narrower band draws over a wider one. No bandplan ships with TSDR: put bandplan files in the `bandplans` folder of the
configuration directory, then `bandplan list` lists them, `bandplan load <name>` shows one (`.json` may be left off;
TSDR remembers it), `bandplan off` hides it and `bandplan show` tells which is shown. A bandplan is a JSON file:

```json
{
  "name": "Example",
  "country_name": "United States",
  "country_code": "US",
  "author_name": "Your name",
  "author_url": "",
  "bands": [
    {"name": "2 m", "type": "amateur", "start": 144000000, "end": 148000000},
    {"name": "FM broadcast", "type": "broadcast", "start": 88000000, "end": 108000000}
  ]
}
```

Frequencies are in Hz. A band's type sets its color: `amateur`, `broadcast`, `aviation`, `satellite`, `military` and
`marine` have their own, any other is gray.

### 2.7 Recording and playback

**Record.** `record for 10` records 10 seconds of the captured band; `record start` and `record stop` record until you
stop. Recordings are FLAC files of 16-bit I and Q samples, with the sample rate, the frequency and the gain as tags,
saved in `samples/` in the directory you started TSDR from. `--sr 25k` records only the band centered on the dial, at
that rate.
Recording needs the system's libFLAC (Debian and Ubuntu: `sudo apt install flac`; macOS: `brew install flac`).

- `--output` names a file or a folder (one that exists, or one ending in `/`, made if missing; `~` is your home
  folder). A recording never replaces a file: a name already taken gets `-2`, `-3` and so on, and the notice at the end
  gives the name saved.
- `config --flac-level 0` to `8` sets the compression (1 by default, about a quarter of a core at 16 MS/s;
  remembered). Higher levels save a little space for much more CPU.

**Play a recording back.** Add it as a radio of the `iq-file` type:

```
add rec --type iq-file --path samples/<name>.flac --frequency 146.52M
start rec
```

`--frequency` is the frequency the recording was made at, the `freq=` in its name: TSDR doesn't read it from the file,
and without it the recording plays as if centered on 100 MHz.

The older `.cu8.zst` and `.cf32.zst` files play too. A recording's capture can't be retuned, so TSDR tunes freely
within it.

### 2.8 Panels

Panels dock at the left, right and bottom edges. Each edge shows one panel at a time: a panel's key shows it (hiding
the one shown on its edge) and hides it again. A new configuration shows none.

| Key | Panel (`id`) | Edge | What it shows |
|---|---|---|---|
| `1` | Decoder (`decoder-output`) | left | The text decoders' messages (FLEX, APRS, NAVTEX, ACARS, FSK, RTTY, FT8/FT4, CW's Morse) |
| `2` | The decoder's panel (`demod`) | left | The panel of the decoder running, titled by it: RDS, DAB, ADS-B, DMR, TETRA, P25, SSTV |
| `3` | Stats (`stats`) | right | The radio's and the decoders' statistics (the LO's place, the analog filter, VSQ's verdict); in image mode, a constellation |
| `4` | Performance (`performance`) | right | The time each processing stage takes, in milliseconds |
| `5` | Directory (`directory`) | bottom | Public SpyServer and KiwiSDR receivers ([2.1](#21-radios)) |
| `6` | Memories (`memories`) | left | The memories ([2.6](#26-memories-the-band-stack-and-bandplans)) |
| `?` | Keys (`keys`) | right | The list of keys, and the P25 call log's tags |

`Alt+1` to `Alt+6` move a panel to the next edge, in the order left, bottom, right. TSDR remembers the layout. In the
console: `panel list` lists the panels by edge, `panel show <id>` and `panel hide <id>` show and hide one, `panel move
<id> left|right|bottom` moves one (`--index` sets its place on the edge), and `panel strips off` hides the panel bar
(the keys still work; `on` or `toggle` bring it back).

A decoder's panel can take the keys for its own views and choices: `Tab` gives them to the P25 panel, and `Tab` or
`Escape` gives them back; in the systems view, `Escape` first goes back from a system's sites
([2.10](#210-p25-trunked-radio)).

### 2.9 Decoders

Press `D`, then the decoder's key, or use `demod <name>` with the names `demod -h` lists (`adsb`, `dab`, `acars`,
`dmr`, `flex`, `fsk`, `navtex`, `aprs`, `rtty`, `sstv`, `tetra`, `ft4`, `ft8`, `p25`); `D o` and `demod off` turn it
off. A decoder that needs a
higher sample rate than the radio's says so in the tuner (`Needs ≥ 2.4 MS/s`). The text decoders write their messages
to the Decoder panel (`1`); the others have a panel of their own, the decoder's panel (`2`).

| Decoder | Key | What it decodes | Output |
|---|---|---|---|
| ADS-B | `D a` | Aircraft's 1090 MHz Mode S extended squitter; needs at least 2.4 MS/s | Its panel: a map and a table |
| DAB | `D b` | DAB+ radio (Mode I, a 1.536 MHz channel); needs at least 2.048 MS/s | Its panel: the ensemble, its services, the station's label, text, codec and slideshow |
| ACARS | `D c` | Aircraft data link messages on VHF AM (2400 baud MSK) | Decoder panel |
| DMR | `D d` | DMR voice (AMBE+2), both timeslots | Its panel: the repeater, each slot's state, the quality |
| FLEX | `D f` | FLEX paging (1600 baud 2-FSK) | Decoder panel |
| FSK | `D k` | Generic FSK text: the baud rate, shift and polarity found by itself unless given (options below) | Decoder panel |
| NAVTEX | `D n` | NAVTEX maritime safety broadcasts (SITOR-B, 100 baud) | Decoder panel |
| APRS | `D p` | APRS packets (AFSK 1200 baud, AX.25) | Decoder panel |
| RTTY | `D r` | Radioteletype: the baud rate, shift and polarity found by itself unless given (45.45 baud, 170 Hz, ITA2 to start) | Decoder panel |
| SSTV | `D s` | Slow-scan television pictures (Martin, Scottie, Robot, PD 50 to 290, Pasokon, Wraase SC2) | Its panel: the mode, the lines, the picture in image mode |
| TETRA | `D t` | TETRA (π/4-DQPSK, ACELP voice) | Its panel: the network, the slots, the calls, the quality |
| FT4, FT8 | `D 4`, `D 8` | WSJT-X's FT4 and FT8 | Decoder panel |
| P25 | `D 5` | P25 Phase 1 ([2.10](#210-p25-trunked-radio)) | Its panel ([3.5](#35-the-p25-panel)) |

Two decoders come with a mode: **RDS** runs whenever you listen in WFM (its panel shows the station's PI, name, program
type, radio text and the reception), and **CW** decodes the Morse it plays into the Decoder panel.

**DMR.** Both timeslots are decoded; `t` and `T` choose the one heard: auto (the first call keeps the audio), TS1, TS2,
or both at once (TS1 left, TS2 right). `demod dmr --slot auto|1|2|both` sets it from the console. DMR hears a second
repeater on the same frequency (each is told apart by its color code, shown in the panel) and radios in direct mode.

**SSTV** decodes the mode you are in instead of switching it: NFM for SSTV on 2 m (145.600 MHz), USB on HF or 144 MHz
SSB; the bandwidth, squelch and audio stay yours, and the tuner reads `FM + SSTV`. With no audio mode on, it starts in
NFM above 30 MHz and USB below. `D o` then turns off only the decoder, and `d` keeps it across NFM, USB, LSB and AM (in
the console: `demod sstv`, `demod sstv off`; `demod <mode>` keeps it). It begins a picture at its start, or joins one
under way. `--sstv-mode martin_m1` forces a mode.

**FSK and RTTY** take `--preset dwd|ham|weather75`, `--baud`, `--shift <Hz>|auto` and `--reverse` (mark and space
swapped); FSK also takes `--alphabet ccir476|ita2` and `--framing sitor_b|start_stop`. Both find the baud rate, the
shift and the polarity by themselves unless you give them. For example: `demod fsk --preset weather75`.

**DAB.** `dab list` lists the ensemble's services, and `dab select <label>` (or a part of it, or the service's hex ID)
chooses one; without one, the first audio service plays. A click on a service in the DAB panel chooses it too.

**FT8 and FT4** decode in the protocols' 15 s and 7.5 s time slots, by the clock: keep the computer's clock right,
or let TSDR correct its times from an NTP server (`time ntp on`). Tune the dial to the band's FT8 or FT4 frequency
(14.074 MHz for FT8 on 20 m).

### 2.10 P25 trunked radio

TSDR decodes P25 Phase 1 (C4FM, or CQPSK as simulcast sites send it) and follows trunked systems' calls. Phase 2 (two
slots per channel) is not decoded yet.

![TSDR following a P25 system: the P25 panel's call log, talkgroups by name](docs/files/manual-p25-call-log.png)

- At a **control channel**, the P25 panel shows the system and site, the adjacent sites, and the calls as they are
  granted (talkgroup, frequency, encryption and emergency flags).
- At a **voice channel**, you hear its IMBE speech, with the call's talkgroup and talker.
- From a site's control channel, TSDR **follows calls** on a second channel inside the capture while the control
  channel keeps decoding, one call at a time.

**Start P25.** Tune to a site's control channel and press `D`, then `5` (`demod p25` in the console). Starting P25
selects free tuning, so the capture stays on the site while the dial is on its control channel. `2` shows or hides the
decoder panel, the P25 panel in this mode;
`Tab` gives it the keys, `←` and `→` switch its views (active channels, talkgroups, call log, units, systems), and `Tab`
or `Escape` gives the keys back. The panel's lines, columns and tags are in [3.5](#35-the-p25-panel).

**Put the capture on the site.** A call can be followed only on a channel inside the capture. `c` centers the capture on
the site's channels (those heard, and those a sites import lists), at the sample rate as it is: TSDR never changes the
rate on its own. It holds as many of the control channel's band's channels as the rate allows, the control channel
always, keeps the LO at least 50 kHz from every one of them on a radio whose LO shows in its capture (the Pluto+, a
HackRF, a LimeSDR), and names those left outside. `p25 fit` also raises the rate when the site needs more, never
lowering it. A radio with a list of rates (the Airspy: 2.5 or 10 MS/s) goes to the lowest listed rate that holds the
site, or else its highest. A radio with a range of rates goes to the next whole MS/s, never past the maximum you set
once for it, for example `config --max-sample-rate 16M`; without that setting it isn't raised.

**Choose the talkgroups followed.** By default TSDR follows every talkgroup it hears. In the panel (after `Tab`):

- Space or Enter on a talkgroup's row follows it or stops; a followed talkgroup's row is colored.
- `a` follows every talkgroup heard and `n` none, and newly heard ones the same way (`y` confirms; the system is the
  one shown when you pressed the key). `N` alone sets whether newly heard talkgroups are followed.
- `s` sorts the talkgroups by number or by last heard; `t` lists those heard on this NAC or the whole system's
  (imported ones never heard included).

In the console: `p25 follow 1801 1802 on`, `p25 follow all`, `p25 new off`.

**Give a talkgroup priority.** `p` on a talkgroup makes it the system's priority talkgroup (`p` on it again: none; `p25
priority 1801`, `p25 priority none`). Its calls take the second channel at once from another talkgroup's call, which is
taken again when the channel frees if it is still on the air; a flagged call whose encryption isn't known yet waits its
turn. The priority talkgroup is followed, marked `P` in the channels, talkgroups and call log views and named in the
panel's header; turning it off, `n` and `Delete` clear it.

**Handle encrypted talkgroups.** An encrypted call is muted, and its talkgroup's encryption is named when its calls show
it (AES, DES, ADP, ...). TSDR learns which talkgroups are encrypted and skips their calls; `e` (or `p25 rescan <TG>`)
looks again at a talkgroup's next encrypted call, keeping the keys learned, and `p25 rescan <TG> --forget` forgets what
was learned of its encryption.

**Name talkgroups and units.** `r` on a talkgroup (or, in the units view, a unit) prompts for an alias on the status
line; an empty one removes it. In the console: `p25 alias 1801 Fire Dispatch`, `p25 alias 1801 --clear`, `p25 unit
alias 1234567 Engine 5`.

**Import names from RadioReference.** `p25 import <file>` reads a talkgroup export of a trunked system (RadioReference's
Download menu: the columns Decimal, Hex, Alpha Tag, Mode, Description, Tag, Category; CSV or TSV) into the system being
heard, or the one named with `--system <WACN>-<SYSID>` (in hex, as RadioReference shows them). Its alpha tags name the
talkgroups (an alias of yours comes first), and its modes hint at encryption until the talkgroup's own calls show it
(`ENC (RR)`, `mix (RR)`). An import never removes a talkgroup; new ones follow the setting for newly heard ones, or
`--follow on|off`.

**Import sites.** `p25 import <file>` also reads a sites CSV, told apart by its header: one row per site with the
columns `wacn, sysid, rfss, site, nac, name, county, control_channels_mhz, voice_channels_mhz` and, optionally,
`system_name`. WACN, system ID and NAC are in hex as RadioReference shows them, RFSS and site in decimal, the channels
in MHz separated by `;`; a blank NAC, name, county or voice list is fine, and other columns are ignored. A file with a
bad row is refused, naming its line, and nothing is imported. Importing a system's sites again replaces what its earlier
import gave (a site no longer in the file loses it) and keeps what was heard. Imported sites' NACs name their system in
the talkgroups view before its broadcasts do, and a system named by a sites import shows its name in the panel's header.
A sites file names its systems itself, so `--system` and `--follow` (for talkgroup exports) are refused with it.

For example, a sites file with one site:

```
wacn,sysid,rfss,site,nac,name,county,control_channels_mhz,voice_channels_mhz,system_name
BEE00,152,1,7,15A,North Hill,Lake,851.0125;851.2625,851.5125;852.0125,Example County Radio
```

**Make the CSVs from a RadioReference page.** Save a trunked system's page from Firefox or Chrome as PDF (Print, then
Save to PDF or Save as PDF; the page prints on A3 whatever paper is chosen), then run the helper in TSDR's repository
(it needs `pdftotext`, from poppler-utils):

```
python3 tools/rr_page_to_csv.py <page.pdf> <folder> [<prefix>]
```

It writes the system's sites (with its name) and talkgroups as `<prefix>_sites.csv` and `<prefix>_talkgroups.csv` for
`p25 import`, and four files for you: the system, every site frequency, a capture plan per site and band, and the
talkgroup categories' notes. It reads the page by its layout, so a page it doesn't recognize is refused, saying so.
Check its counts against the page: when something doesn't add up (a site's frequencies against the page's count) it
lists it and exits with status 1. The helper isn't part of TSDR's package, since RadioReference's layout changes on its
own schedule.

![The P25 panel's systems view, a system's sites open](docs/files/manual-p25-systems.png)

**Choose a site.** The systems view lists every system TSDR knows; Enter opens a system's sites, and Enter on a site
chooses it: the dial goes to its control channel and the capture is centered on it, as `c` does, at the rate as it is.
Each site's row says what this radio would hold of it at that rate: `all`, `n of m` of its band's channels, or `fixed`
on a radio whose capture can't move. `Escape` goes back from the sites to the systems (elsewhere it gives the keys
back); the system open stays open while you look at the other views. In the systems view, Space and the talkgroup keys
only list the view's keys, so a stray key can't retune the radio. In the console, `p25 sites [<system>]` lists a
system's sites (the system heard when none is named), and `p25 site <system> <site>` chooses one:

```
p25 sites "Example County Radio"
p25 site BEE00-152 1-7
```

The control channel tuned is the one heard within the last 24 hours, else the first imported, else the one heard longer
ago. A site never heard is tuned to the first control channel its import lists, which may be an alternate the site
isn't using; TSDR doesn't search the others yet, but once the site's broadcasts are heard (on any of them), its control
channel is the one used.

**See the units.** The units view lists every unit heard on the system, this session's first: when it was last seen,
the talkgroup it last talked on, its transmissions, and on the cursor row the talkgroup it last affiliated to and its
last site. `p25 units` lists them in the console.

**Keep an activity log.** `p25 log <file>` writes a CSV row for every call as it ends: its radio, start, duration,
system, NAC, talkgroup and name, frequency, outcome, encryption, emergency flag, and the units heard talking. `p25 log
off` stops it, and `p25 log` says where it goes. The file is yours: TSDR only appends to it, and makes it again if it
is deleted. A file TSDR makes is readable by you alone on Linux and macOS; one that already existed keeps its
permissions. A write that fails stops the log and says so.

### 2.11 The P25 database

TSDR keeps what it learns of P25 systems, and your choices, in `p25.sqlite3` in the configuration directory
([3.4](#34-files)):

- the systems and sites heard and imported, with their names;
- every talkgroup's choice (followed or not, priority), its name and alias, what was learned of its encryption, and the
  NACs it was heard on and when;
- every unit heard, with your aliases.

The call log is not kept: it shows this session's calls. For a lasting record of the calls, keep an activity log
([2.10](#210-p25-trunked-radio)).

**When it is saved.** Your changes are saved as you make them; what the decoder hears is saved every minute, when you
leave P25 and when you exit. The database opens when P25 is first turned on, so the `p25` commands that use it need P25
on the radio (`D 5`) first. While it loads, about a second, the radios running P25 are paused (an IQ file's playback
waits) and changes are refused (try again once it is loaded); startup commands and `--headless` lines wait for the
load.

**See what it holds.** The P25 panel's systems, talkgroups and units views ([3.5](#35-the-p25-panel)); in the console,
`p25 talkgroups`, `p25 units`, `p25 sites`, and `p25 db` for the file, its state and what isn't saved.

**Remove entries.** `Delete` in the panel forgets the row under the cursor (`y` confirms):

- a **talkgroup** (`p25 delete <TG>...`): its choice, name and what was learned of it; heard again, it starts afresh;
- a **unit** (`p25 unit delete <ID>...`): its alias and what was heard of it;
- a **site**, in a system's sites: heard again it comes back as heard, imported again as imported;
- a **system**, in the systems view (`p25 system delete <system> --yes`): everything that is its, its sites,
  talkgroups and units with their names and choices, in one transaction. The question says how many of each go.
  Without `--yes`, the command only says what would go.

A system deleted while it is decoded closes its calls into the log, and comes back with the defaults once its
broadcasts name it again.

For example, after a trip: you listened to a system away from home and don't want it in the database. Find its name in
the systems view (or `p25 sites`), then:

```
p25 system delete "Faraway County Radio"
p25 system delete "Faraway County Radio" --yes
```

The first command lists what would go; the second removes it.

**Keep it in memory only.** Start TSDR with `--no-p25-db`: P25 then keeps everything in memory, and nothing is read
from or written to the file. On Windows TSDR doesn't use the database at all: P25 always keeps everything in
memory there.

**Back it up.** Close TSDR, then copy `p25.sqlite3`, with `p25.sqlite3-wal` if one is there (after a crash it holds
the latest changes). To restore, close TSDR, remove any `p25.sqlite3-wal` and `p25.sqlite3-shm`, and copy the files
back.

**Upgrades.** A newer TSDR updates the file in place, after keeping a copy as it was (`p25.sqlite3.v<N>.bak`). An older
TSDR doesn't read a newer file: it leaves it as it is and keeps everything in memory, saying so.

**A second TSDR.** A second TSDR running at the same time reads the file but doesn't change it, and says so. A file
TSDR can't read (damaged, newer, not its own) is left as it is, and P25 keeps everything in memory only; `p25 db` shows
the state.

**Where it can live.** Keep `p25.sqlite3` a plain file in the configuration directory on a local disk: like any SQLite
database, it isn't safe on a network file system or under a second name (a link to it from another directory).

## 3. Reference

### 3.1 Keys

The keys by where the focus is; TSDR's own list (`?`, `keys`) gives the same keys, worded more briefly in places.

#### The spectrum (no console or panel focused)

| Keys | What they do |
|---|---|
| `f` | Type a frequency on the status line (MHz, or k/M/G) |
| `←` / `→` | Tune down / up one step |
| `Shift+←` / `Shift+→` | Tune down / up one coarse step |
| `Alt+←` or `Ctrl+←` / `Alt+→` or `Ctrl+→` | Tune down / up one fine step |
| `[` / `]` | Jump to the previous / next signal or memory in the captured band (while SEARCH runs: a signal in its range, SEARCH keeps running) |
| `s` / `S` | Cycle the tuning step forward / backward |
| `c` | Toggle center and free tuning (while P25 runs: center the capture on its site) |
| `o` / `O` | Put the LO below / above the dial (again: no offset) |
| `Ctrl+1` to `Ctrl+9` | Recall a band-stack slot |
| `Ctrl+0` | A/B: swap the current tuning with the previous one |
| `/` | Start / stop SEARCH for active channels in the band |
| `{` / `}` | Put SEARCH's lower / upper edge at the dial |
| `x` | Lock out the current channel for this session |
| `X` | Lock out the current channel for good (a memory tagged `lockout`) |
| `Ctrl+X` | Unlock the current channel, or else drop all session lockouts |
| `v` | VSQ on / off: SEARCH skips transmissions without speech |
| `↑` / `↓` | Increase / decrease the channel bandwidth |
| `Alt+↑` or `Ctrl+↑` / `Alt+↓` or `Ctrl+↓` | Increase / decrease the channel bandwidth finely |
| `g` / `G` | Decrease / increase the RF gain |
| `Ctrl+G` | Toggle AGC |
| `u` / `U` | Lower / raise the squelch threshold |
| `Ctrl+U` | Disable the squelch |
| `Shift+↑` / `Shift+↓` | Increase / decrease the volume |
| `n` | Toggle RNNoise denoising |
| Space | Pause / resume the focused radio (starts it when stopped; `stop` stops it) |
| `d`, then a key | Switch demodulator: `w` WFM, `n` NFM, `a` AM, `u` USB, `l` LSB, `c` CW, `o` off |
| `D`, then a key | Switch decoder: `a` ADS-B, `b` DAB, `c` ACARS, `d` DMR, `f` FLEX, `k` FSK, `n` NAVTEX, `p` APRS, `r` RTTY, `s` SSTV, `t` TETRA, `4` FT4, `5` P25, `8` FT8, `o` off |
| `t` / `T` | DMR: the timeslot heard, auto > TS1 > TS2 > both (L/R), and the other way |
| `i` | Toggle image mode |
| `k` / `j` | Narrow / widen the spectrum span |
| `h` / `l` | Raise / lower the noise floor (the spectrum's dB minimum) |
| `H` / `L` | Raise / lower the ceiling (the spectrum's dB maximum) |
| `C` | Re-center a panned view on the dial |
| `m` | Save a memory at the current frequency |
| `M` | Edit the nearest memory |
| `Ctrl+M` | Delete the nearest memory (`y` confirms) |
| `1` to `9` | Toggle the panel mapped to that key |
| `Alt+1` to `Alt+9` | Move the mapped panel to the next edge (left, bottom, right) |
| `?` | Show / hide the list of keys |
| `Tab` | Give the decoder's panel the keys (P25: its views and choices); `Tab` or `Escape` returns them |
| `` ` `` | Focus the command console |

While the focused radio is paused, the keys that operate it are ignored; Space, the console, the panel keys (`1` to
`9`, `Alt+1` to `Alt+9`, `?`) and the display keys (`i`, `k`, `j`, `h`, `l`, `H`, `L`, `C`) still work, but not `Tab`.
`Ctrl+0` to `Ctrl+9` and `Ctrl+M` need a terminal with the kitty keyboard protocol (`tsdr doctor` checks).

#### The console (focused with `` ` ``)

| Keys | What they do |
|---|---|
| Enter | Run the command |
| `` ` `` | Return the focus to the spectrum |
| `Tab` / `Shift+Tab` | Open or cycle the autocomplete menu forward / backward |
| `Escape` | Dismiss the autocomplete menu, or return the focus to the spectrum |
| `↑` or `Ctrl+P` / `↓` or `Ctrl+N` | Previous / next history entry |
| `Ctrl+R` | Search the history |
| `Ctrl+L` | Clear the console |

#### The P25 panel (focused with `Tab`)

| Keys | What they do |
|---|---|
| `Tab` | Give the keys back to the spectrum |
| `Escape` | In the systems view: back from a system's sites; elsewhere, give the keys back |
| `↑` or `k` / `↓` or `j` | Cursor up / down a row |
| `PgUp` / `PgDn` | Cursor up / down a page |
| `Home` / `End` | Cursor to the first / last row |
| `←` / `→` | Previous / next view: active channels, talkgroups, call log, units, systems |
| Space | Follow the cursor row's talkgroup, or stop |
| Enter | As Space; in the systems view: open the system, or choose the site (the radio tunes to it) |
| `a` | Follow every talkgroup heard (`y` confirms) |
| `n` | Follow none (`y` confirms) |
| `N` | Whether newly heard talkgroups are followed |
| `e` | Look again at the talkgroup's next encrypted call (its keys kept) |
| `p` | The priority talkgroup: its calls take the second channel at once (`p` again: none) |
| `s` | Sort the talkgroups by number or by last heard |
| `t` | Talkgroups: this NAC's, or the whole system's |
| `r` | Name the talkgroup or unit: an alias (empty: none) |
| `Delete` | Delete the talkgroup, unit, site or system: forget it (`y` confirms) |

Volume, the console, `?`, the `Ctrl` keys (but `Ctrl+M`) and `Alt+1` to `Alt+9` still work while the panel has the
keys; other keys show the panel's hint.

#### Prompts

| Where | Keys |
|---|---|
| `Frequency: ` (after `f`) | The console's line editing; `↑` / `↓` (or `Ctrl+P` / `Ctrl+N`) browse the frequencies typed before; Enter tunes (an empty line cancels); `Escape` cancels |
| `Alias for TG ...: ` (after `r` in the P25 panel) | Starts with the current alias; Enter sets it (an empty line removes it); `Escape` cancels |
| `d` or `D`, then a key | The key picks the mode or decoder; any other key, or 5 s, cancels |
| `... Press y to confirm` (`Ctrl+M`; the P25 panel's `a`, `n`, `Delete`) | `y` confirms; any other key cancels, as do 2 s (`Ctrl+M`) or 5 s (the P25 panel) |
| Renaming a memory (`M`), the Memories and Directory panels' filters and notes | Typing edits (`Backspace`, `Delete`, `←`, `→`, `Home`, `End`); Enter keeps it, `Escape` leaves it |

### 3.2 Console commands

Every command prints its usage and options with `-h`; run without arguments, some act instead (`remove` removes the
focused radio, `start` and `stop` act on it, `exit` leaves). Values take SI suffixes
where they are frequencies or rates: `100.1M`, `430k`, `2.4M`. Commands that act on a radio take `--device <name>` for
one other than the focused radio.

| Command | What it does | Example |
|---|---|---|
| `add <name> --type <type> [options]` | Add a radio ([2.1](#21-radios)) | `add rtl0 --type rtlsdr` |
| `audio device list`, `audio device set <name>`, `audio sources` | List or choose the sound device; list the audio sources | `audio device set default` |
| `bandplan list`, `load <file>`, `off`, `show` | Bandplan overlays ([2.6](#26-memories-the-band-stack-and-bandplans)) | `bandplan load usa.json` |
| `config [options]`, `config show` | The focused radio's settings: rate, gain, AGC, bandwidth, span, tuning, LO offset, analog filter, frame rate, a network radio's host, de-emphasis, FLAC level | `config --sample-rate 2.4M` |
| `dab list`, `dab select <station>` | DAB stations ([2.9](#29-decoders)) | `dab list` |
| `demod <mode> [options]` | Choose the mode or decoder; `demod off` stops | `demod nfm --deviation 2.5k` |
| `denoise [on\|off]` | RNNoise denoising | `denoise off` |
| `directory list\|refresh\|show\|add\|remove\|favorite\|unfavorite\|favorites\|flag\|unflag\|note\|ping` | The public SpyServer and KiwiSDR directories ([2.1](#21-radios)) | `directory list --band 14.2M --free` |
| `exit`, `quit` | Leave TSDR | `exit` |
| `f <frequency>` | Tune the dial | `f 146.52M` |
| `help` | List the commands | `help` |
| `keys` | List the keys | `keys` |
| `list` | List the radios | `list` |
| `memory add\|list\|remove\|recall\|tags` | Frequency memories ([2.6](#26-memories-the-band-stack-and-bandplans)) | `memory add 146.52M Calling --mode NFM --tags simplex` |
| `p25 <subcommand>` | P25 trunking (below) | `p25 talkgroups` |
| `panel list\|show\|hide\|move\|strips` | The panels ([2.8](#28-panels)) | `panel move stats right` |
| `paths` | Show the configuration directory and its contents | `paths` |
| `record for <seconds>`, `record start`, `record stop` | Record IQ ([2.7](#27-recording-and-playback)) | `record for 10 --sr 25k` |
| `remove [<name>]` | Remove a radio | `remove rtl0` |
| `search [on\|off\|lockout\|unlock] [options]` | SEARCH ([2.5](#25-search-and-the-voice-squelch)) | `search on --low 146M --high 147M` |
| `soapy probe [--driver <name>] [--remote <host>]` | List the SoapySDR devices | `soapy probe` |
| `squelch [on\|off] [--threshold <dBFS>] [--hang <ms>]` | The squelch | `squelch on --threshold -60` |
| `start [<name>]`, `stop [<name>]` | Start or stop a radio | `start rtl0` |
| `time show\|hide\|timezone\|ntp` | The tuner's clock: shown or not, its time zone (`clear`: the system's), an NTP server (`on`: pool.ntp.org, `off`, or a host) | `time timezone UTC` |
| `use <name>` | Choose the focused radio | `use rtl0` |

For diagnosis: `pipeline` shows a radio's processing pipelines (`pipeline add` and `pipeline remove` change them),
`trace` shows tracing statistics, `echo` prints its arguments, and `dump-model` and `dump-tree` print the screen's
internal model.

**`p25`** ([2.10](#210-p25-trunked-radio), [2.11](#211-the-p25-database)); the commands that use the database need
P25 on the radio (`D 5`) first, and the talkgroup and unit commands act on the system being decoded:

| Subcommand | What it does |
|---|---|
| `p25 follow <TG>... on\|off`, `p25 follow all\|none` | Follow talkgroups or stop; all or none, newly heard ones too |
| `p25 new on\|off` | Whether newly heard talkgroups are followed |
| `p25 priority <TG>\|none` | The system's priority talkgroup |
| `p25 rescan <TG>... [--forget]` | Look again at a talkgroup's next encrypted call (`--forget`: forget what was learned of its encryption) |
| `p25 alias <TG> <name>`, `p25 alias <TG> --clear` | Name a talkgroup, or remove the name |
| `p25 delete <TG>...` | Forget talkgroups (heard again, they start afresh) |
| `p25 talkgroups` | List the talkgroups heard |
| `p25 unit alias <ID> <name>\|--clear`, `p25 unit delete <ID>...` | Name or forget units (a name beginning with `-`: `p25 unit alias <ID> -- <name>`) |
| `p25 units` | List the units heard and named (this session's first) |
| `p25 import <file> [--system <WACN>-<SYSID>] [--follow on\|off]` | Read a RadioReference talkgroup export or a sites CSV |
| `p25 sites [<system>]` | A system's sites, heard and imported |
| `p25 site <system> <site>` | Tune the site's control channel and center the capture on it |
| `p25 fit` | Raise the capture's rate as the site needs, and center it on the site |
| `p25 system delete <system> [--yes]` | What deleting the system would remove; with `--yes`, delete it |
| `p25 db` | The database: its file, its state, what isn't saved |
| `p25 log <file>`, `p25 log off`, `p25 log` | The activity log: start it, stop it, show where it goes |

A system is named by its name or as `<WACN>-<SYSID>` in hex (`BEE00-152`); a site as `<RFSS>-<site>` or by its
number.

### 3.3 Command-line options

```
tsdr [-h] [-e COMMAND] [--version] [--headless] [--no-p25-db] [-v]
tsdr doctor [--check] [--json]
```

| Option | What it does |
|---|---|
| `-h`, `--help` | Show the help and exit. |
| `-e COMMAND`, `--exec COMMAND` | Run a console command at startup; repeat it for several, run in order. |
| `--version` | Print the version and exit. |
| `--headless` | Run without the screen: the log goes to standard output, and commands are read from standard input. |
| `--no-p25-db` | Keep P25's talkgroups and choices in memory only (no `p25.sqlite3` in the configuration directory). |
| `-v`, `--verbose` | Log at the DEBUG level (the default is INFO), in `tsdr.log` and on standard output when headless. |
| `tsdr doctor` | Check the terminal and the environment, interactively. |
| `tsdr doctor --check` | Print a text report and exit: 0 when everything required works, 1 when something fails. |
| `tsdr doctor --json` | Print the diagnostics as JSON and exit, to share them. |

Example: start headless, play a recording with P25 on, and leave the database alone. The recording was made with the
capture centered on 855.9 MHz; `f` puts the dial on the site's control channel, 858.4875 MHz, inside it:

```
tsdr --headless --no-p25-db -e "add rec --type iq-file --path site.flac --frequency 855.9M" \
  -e "start rec" -e "f 858.4875M" -e "demod p25"
```

### 3.4 Files

TSDR keeps its settings and data in a configuration directory of your own:

| System | Directory |
|---|---|
| Linux | `~/.config/tsdr` (or `$XDG_CONFIG_HOME/tsdr`) |
| macOS | `~/Library/Application Support/tsdr` |
| Windows | `%LOCALAPPDATA%\tsdr\tsdr` |

The `paths` command prints its exact place and what it holds. The environment variable `TSDR_CONFIG_DIR` puts it
elsewhere, for example to try TSDR without touching your settings:

```
TSDR_CONFIG_DIR=/tmp/tsdr-test tsdr
```

| File | What it holds |
|---|---|
| `config.toml` | The display (dB range, image mode, the panels' layout, the clock), the audio (volume, denoiser, WFM de-emphasis), the FLAC level, the bandplan shown, each mode's tuning step and the A/B state |
| `devices.toml` | The radios, each with its connection and settings (frequency, mode, rate, gain, view, squelch), and which is focused |
| `memories.toml` | The memories |
| `band_stack.toml` | The band stack: its bands and their registers |
| `public_devices.toml` | The Directory panel's favorites (with your notes) and the receivers flagged as dead |
| `history`, `frequency_history`, `p25_alias_history`, `p25_unit_alias_history` | The console's history and the prompts' |
| `p25.sqlite3` | The P25 database ([2.11](#211-the-p25-database)), with SQLite's `p25.sqlite3-wal` and `p25.sqlite3-shm` beside it while it is open, and `p25.sqlite3.lock` (the TSDR holding its lock writes the file) |
| `p25.sqlite3.v<N>.bak` | A copy of the P25 database as it was before an upgrade |
| `bandplans/` | Your bandplans ([2.6](#26-memories-the-band-stack-and-bandplans)) |
| `tsdr.log`, `tsdr.log.1` to `tsdr.log.4` | The log: each start begins a new one and keeps the four before it (`tsdr.log.1` is the last session's) |
| `doctor-report.json` | `tsdr doctor`'s export, when you make one |
| `<file>.unreadable-<date>` | A settings file TSDR couldn't read or use, set aside as it was (TSDR says so when it starts) |

Elsewhere: recordings go to `samples/` in the directory you start TSDR from, unless `--output` says otherwise
([2.7](#27-recording-and-playback)), and the P25 activity log goes to the file you name
([2.10](#210-p25-trunked-radio)).

### 3.5 The P25 panel

The panel has three parts: the system on one side, the view in the middle, and the reception on the other (stacked
in a side column, side by side on the bottom edge).

**The system:**

| Line | Example | What it says |
|---|---|---|
| What the dial is on | `Control channel  CC 851.0125` | A control channel (with its frequency; `the site's: ...` when the dial is off it), a voice channel, a data channel, or `No P25 signal` |
| NAC | `NAC 293` | The network access code heard |
| System | `SYS 2A1  WACN BEE00  <name>` | The system ID, the WACN, and the system's name when an import gave one |
| Site | `RFSS 1  SITE 7` | The RFSS and site numbers |
| Adjacent sites | `4 adjacent sites` | The sites the control channel announces |
| Calls outside | `2 call(s) outside the capture` | Calls granted on channels the capture doesn't hold (in yellow) |
| Capture | `capture 850.200-852.600` | The band the capture holds, in MHz |
| Site | `site ...` and a remedy | When the site doesn't fit the capture (in yellow): `press c to center the capture on the site`, `p25 fit`, or the rate it needs |

**The reception:** `● LOCKED` or `○ SEARCHING`; `TSBK nn%`, the control channel's messages decoded (green from 80 %,
yellow from 50 %, else red), or `LDU n` on a voice channel; the SNR; the frequency offset; the messages received.

**The view's header** names the views (the current one in bold, or `◂ TITLE ▸` in a side column), then the settings:
`new: follow` or `new: skip` (newly heard talkgroups), in the talkgroups view `all` or `NAC xxx` (with the system it
implies), and `priority TG n`. `Tab: keys` shows while the panel doesn't have the keys. Lines that may follow it: the
database's state, in yellow, when it isn't saving (`P25 database loading`, `read-only`, `not used`, or changes not
saved yet); the calls granted outside the capture (in yellow); the call heard now (`▶ TG 1801`, with `ENC muted` in red
or `EMERG`); `y to confirm`, in reverse video, while a choice waits for `y`; `Following needs the control channel`.

**The views' columns.** A column's short form is used in a side column, its long form on the bottom edge.

| View | Columns |
|---|---|
| Active channels | `▶` (the call followed now), `P` (priority), the frequency, `TG n`, its name, `EMERG`, the encryption, the SNR, the age, `outside` (not in the capture); one row per talkgroup, newest first |
| Talkgroups | `P`, `TG n`, its name, the encryption, when it was last heard (`5m`), its calls (`12x`); sorted by number or last heard (`s`), this NAC's or the whole system's (`t`) |
| Call log | The start time, `P`, `TG n`, its name, the outcome (below), the duration, `°` for a call on another system, the frequency, and that system's name; newest first |
| Units | The unit ID, its alias, its last talkgroup, when it was last heard, its transmissions (`3x`); this session's units first |
| Systems | The name, `<WACN>-<SYSID>`, its sites (heard / imported), talkgroups, units, when it was last heard, its NACs; sorted by name; the system decoded is colored |
| A system's sites | `<RFSS>-<site>`, its name, NAC, what this radio would hold (`all`, `n of m`, `fixed`, `none`), when it was last heard, its voice channels, bands, its first control channel, county; the site decoded is colored |

With the keys, the cursor's row is reversed and a line of detail follows it (a click on a row puts the cursor there);
`i/N` shows where you are when the rows don't fit.

**The call log's outcomes** (also in the `?` panel):

| Tag | Meaning |
|---|---|
| `heard` | followed; its audio played |
| `busy` | missed: another call had the one voice channel |
| `off` | its talkgroup isn't followed |
| `enc` | skipped: its talkgroup's encryption is known |
| `learn` | followed muted until its algorithm and key showed |
| `muted` | encrypted voice, left before its algorithm showed |
| `quiet` | followed; no voice came |
| `out` | outside the capture |
| `?ch` | its channel's frequency unknown |
| `ph2` | a Phase 2 channel |

**Encryption** in the channels and talkgroups views: `clr` (clear), the algorithm (`AES`, `DES`, `ADP`, `ALG xx` for
others), `N keys` when several were seen, `+clr` when clear voice was heard too, `ENC?` when calls were flagged
encrypted but no algorithm has shown, `mix?` when some were flagged encrypted and some clear, `e...` while a rescan
(`e`) waits for the next call, a trailing `!` when the flag is known to be wrong, `ENC (RR)` and `mix (RR)` for
RadioReference's modes before the talkgroup's own calls show it, and `?` when nothing is known yet.

**Marks:** a followed talkgroup's row is colored (cyan), the others are dim; `P` marks the priority talkgroup, `▶` the
call followed now, and `EMERG` (bold red) an emergency call.

**While the panel has the keys** (`Tab`, or a click in it), its title reads `P25 · KEYS · Tab/Esc to leave`, its top
border is heavier, and the status line shows `-- P25 --` with the keys' hint; a stray key shows the hint again.

## 4. Known issues

Known in TSDR 0.6.0:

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

## 5. Glossary

| Term | Meaning |
|---|---|
| A/B | `Ctrl+0`: the current frequency, mode and bandwidth swapped with the previous ones. |
| AGC | Automatic gain control: the gain set from the signal's level instead of by hand. |
| Band stack | Nine bands (`Ctrl+1` to `Ctrl+9`) of three registers each, saved as you tune. |
| MS/s | Million samples per second: a radio's sample rate, which sets how wide its capture is. |
| C/N | Carrier to noise: the tuned channel's power over the noise in its bandwidth, in dB. |
| Capture | The band the radio delivers: its sample rate wide, around its center frequency. |
| Center tuning, free tuning | Whether the radio retunes on every dial move (center) or only at the capture's edge (free). |
| Control channel | A trunked system's channel that announces the system and site and grants the calls. |
| CTCSS | Sub-audible tones that open a group's receivers on a shared channel; filtered out of NFM's audio. |
| dBFS | Decibels relative to full scale: the squelch's and SEARCH's levels. |
| Dial | The frequency you listen to. |
| Focused radio | The radio the keys and most commands act on (`use`). |
| IQ | The radio's complex samples, as recordings keep them. |
| LO | The local oscillator: on a zero-IF radio, a spike at the capture's center. |
| Lockout | A channel SEARCH passes over: for this session, or for good as a memory tagged `lockout`. |
| NAC | A P25 network access code: a site's 12-bit code, on every transmission. |
| RBW | Resolution bandwidth: how wide in frequency each point of the spectrum is. |
| Register | One of a band's three saved tunings in the band stack. |
| RFSS | A P25 RF subsystem: a group of sites; a site is named `<RFSS>-<site>`. |
| SEARCH | TSDR's search for active channels within the capture. |
| Site | A P25 system's transmitter location: its control channel and voice channels. |
| Span | How wide a band the spectrum shows; zooming narrows it. |
| Squelch | The mute that keeps the audio closed while the channel is weaker than its threshold. |
| Talkgroup (TG) | A P25 group of users sharing calls, by number; you follow talkgroups to hear their calls. |
| Trunking | Sharing a few channels among many groups: the control channel grants each call a channel. |
| Unit | A P25 radio, by its unit ID. |
| VSQ | The voice squelch: SEARCH skips transmissions without speech. |
| WACN, system ID | A P25 system's wide-area network number and system number; with them TSDR names a system `<WACN>-<SYSID>`. |
| Zero-IF | A radio whose LO sits in the middle of its capture (the Pluto, HackRF, LimeSDR, USRP, bladeRF). |
