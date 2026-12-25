# Changelog

Notable changes to this fork of [floens/tsdr](https://github.com/floens/tsdr), newest first. Each release is a
git tag (`v0.2.0`, ...); `main` on GitHub always holds the latest release. Version 0.1.0 is floens/tsdr as of
[`6b52133`](https://github.com/floens/tsdr/commit/6b52133) (2026-09-12).

The changes in 0.2.0 were also offered upstream as pull requests; their full descriptions (why, cause, change,
testing) are in [PRs.md](PRs.md).

## [0.6.0] - 2026-12-25

P25 Phase 1 with a memory: talkgroup names from RadioReference and your own, and the systems, sites,
talkgroups and units heard, with every choice, kept across sessions; and a user's guide.

### Added

- **P25 Phase 1**, more of it:
  - names and memory: talkgroup names from a RadioReference export (`p25 import`) and your own aliases (`r`,
    `p25 alias`); the systems, sites and talkgroups heard, every choice, name and key learned kept across sessions in
    `p25.sqlite3` (one tsdr writes it; `p25 db`, `--no-p25-db`; not on Windows, where P25 keeps them in memory);
    `Delete` forgets a talkgroup. A system is taken as
    heard once two of its broadcasts name it.
  - a priority talkgroup per system (`p`, `p25 priority`): its calls take the second channel at once from another
    talkgroup's call, which is taken again when the channel frees.
  - units: every unit heard (its last talkgroup, affiliation and site, its transmissions) in a units view and
    `p25 units`, kept across sessions; unit aliases (`r`, `p25 unit alias`); `Delete` forgets a unit.
  - an activity log (`p25 log <file>`): a CSV row for every call as it ends.
  - sites: `p25 import` also reads a sites CSV (each site's NAC, name, county, control and voice channels, and the
    system's name), kept across sessions beside the sites heard; an imported site's NAC names its system in the
    talkgroups view before the system's broadcasts do.
  - placement: `c` and `p25 fit` hold as many of the site's channels as the rate allows (its imported ones too), the LO
    kept clear of them on radios whose LO shows; `p25 fit` raises the rate to the lowest listed rate that holds the
    site, or to the next whole MS/s up to the radio's maximum (`config --max-sample-rate`), never lowering it.
  - choosing a site and deleting a system: `p25 sites`, `p25 site <system> <site>` (the dial on its control channel,
    the capture centered on it at the rate as it is), `p25 system delete <system> --yes` (its sites, talkgroups and
    units, in one transaction); a system's name from a sites import in the panel's header. The P25 database is used
    only with P25 on the device (`D 5` first); while it loads, about a second when P25 first starts, the radio running
    P25 is paused and changes are refused (startup and headless commands wait for it).
  - `tools/rr_page_to_csv.py` (in the repository, not installed): a RadioReference trunked-system page saved as PDF to
    the sites and talkgroups CSVs `p25 import` reads (the system's name on every site row), and four more files.
  - the panel's systems view: every system known, by name, with its sites, talkgroups, units, NACs and when it was
    last heard; `Enter` opens a system's sites (with what this radio would hold of each at its rate) and chooses a
    site, `Delete` deletes a site or a system (`y` confirms), `Escape` goes back.

- **A user's guide**, [MANUAL.md](MANUAL.md): getting started, every feature, and a reference of the keys, the
  console commands and the command-line options. The README is now a short page that leads to it.

### Fixed

- Zooming in (`k`, `Shift+scroll`, `config --span`) in free tuning no longer loses the dial. A pan left from earlier,
  also from an earlier session, made every zoom narrow about it, and the dial could leave the view. Now a zoom in a
  panned view keeps the dial where it is on the screen while it is in view, and the full band has no pan: zooming out to
  it ends the pan, and `config --view` there says so.
- Text with square brackets no longer closes tsdr or loses part of itself:
  - text you type: a frequency on `f`, a command or its arguments, a memory's, a device's or a talkgroup's name;
  - text received: a station's RDS name, an APRS callsign, a DAB label;
  - text from elsewhere: a receiver's name or host in the directory, an error message, a path, a sound device's name,
    `tsdr doctor`'s results.

  Such text now shows as written. Where it reached the status line, the console or a panel, `[/b]` or an unclosed `x[@=`
  closed the app.
- A memory color that isn't hex (`memory add --color bogus`) is refused, and `ff0000` or `#f00` are taken as
  `#ff0000`. Before, such a color was saved and closed tsdr whenever that memory was in view, also at later starts. A
  bad color already saved is dropped at the load, and the memory keeps its mode's color.
- An error from a file or device a command needs is shown as the command's answer. `record start` from a folder tsdr
  can't write to closed the app. `tsdr doctor`'s export (`e`) to a configuration folder it can't write shows the error.
- A save that fails (a full disk, a read-only folder) leaves the saved file as it was, and says so on the status line
  ("Not saved: memories.toml ..."). Before, a full disk could leave half a file, and every memory was gone at the next
  start. A settings or memories file tsdr can't read is set aside (`memories.toml.unreadable-<date>`), not written
  over. One with entries or values it can't use (a hand edit) loads the rest, and a copy as it was is kept: such a file
  no longer stops tsdr from starting. A setting another tsdr version saved that this one doesn't know (a decoder, a
  mode, a sample format), or a timezone this machine lacks, is left out or left unused the same way. A device of a type
  this version doesn't have stays in the file. Each of these is shown when tsdr starts, and printed when it exits if
  it happened then.
- A headless run (`tsdr --headless`) starts from the saved settings, as the app does. Before, a `time` command or a
  memory recall there wrote the defaults over the saved display and tuning settings (the dB window, the clock, the
  layout, the tuning steps).
- `record --output recs/` records into the folder, made if it doesn't exist yet, under the automatic name; before, a
  folder not yet made got a hidden file, `recs/.flac`. A path you type for `record --output` or `add --path` may start
  with `~` for your home folder.
- When libFLAC is missing, the hint says `sudo apt install flac` on Debian and Ubuntu (it brings each release's
  libFLAC); the package it named before exists only on Ubuntu 24.04.
- Audio no longer skips on Linux systems that run the original PulseAudio sound server (PipeWire, the default on most
  current distributions, wasn't affected). After the briefest gap in the audio, PulseAudio held the stream until its
  buffer was full again, while tsdr waited for room to write: the audio stopped for half a second, and tsdr then
  dropped what had piled up, every few seconds.

### Known issues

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

## [0.5.0] - 2026-10-23

P25 Phase 1: a trunking control channel, voice with IMBE, and trunked calls followed from the control channel, in a P25
panel with keys of its own: the work of 2026-10-17 to 2026-10-20 since 0.4.0, in use since.

### Added

- **P25 Phase 1** (`demod p25`, `D 5`), C4FM or CQPSK (simulcast), in a P25 panel:
  - a trunking control channel at the dial: the system and site, the adjacent sites, and the calls as they are
    granted (talkgroup, frequency and slot, encryption and emergency flags);
  - voice at the dial (a trunked system's voice channel, or a conventional channel): IMBE speech, with the call's
    talkgroup and talker; an encrypted call is muted. The bandwidth keys say the channel width is fixed.
  - following trunked calls: with the dial on a site's control channel, the granted calls are followed on a second
    channel inside the capture while the control channel keeps decoding, one call at a time. The panel shows the active
    channels (encrypted ones included), the talkgroups and a call log; Tab gives it the keys to choose the talkgroups
    followed (one, all, none, newly heard), also with the `p25` command. A followed talkgroup's encryption is named
    (AES, DES, ADP...) from its first encrypted call, which plays muted; its later encrypted calls are skipped and its
    clear calls still play; every key learned is kept, and `e` looks again. A call flagged encrypted whose own
    algorithm shows clear plays. The panel says what capture center and rate would cover the site's channels, and
    `p25 fit` sets them; starting P25 selects free tuning, and `c` then centers the capture on the site's channels at
    the rate as it is (the control channel kept inside).
  - the panel: its views filling a side column's height; what the dial is on (control, voice or data channel);
    each active channel's SNR; the call log's start times and outcome tags; the talkgroups heard on this NAC or the
    whole system's (`t`); rows that fit the panel's width, with the cursor row in full below them; a click gives it the
    keys, and while it has them its title, border and the status line say so.
  - Phase 2 comes later.

### Changed

- The decoder panel's default place is the left column, where a decoder's rows fill the height; a saved layout keeps
  its own place (`panel move demod ...`).

### Fixed

- A mode chosen after demodulation was turned off (`d o`, `D o`, `demod off`), also after a restart, starts at its own
  bandwidth, as a change from the last mode does: WFM chosen after NFM or P25 came on at 12.5 kHz.

### Known issues

- FT8/FT4 decode nothing after a pause until the mode is picked again.
- ADS-B, DAB, DMR and TETRA decode nothing, without a warning, after the sample rate changes while they run.
- ACARS can close tsdr when it plays a recording made at 8 or 10 kS/s; FT8/FT4, WFM and TETRA fail on such a
  recording.
- P25: a short voice reply beside a much stronger P25 signal on a neighboring channel can lose much of its audio.
- P25: on a radio without a fixed list of sample rates (a Pluto, an RTL-SDR), `p25 fit` can set a rate beyond the
  radio's when the site's channels spread wider than it can capture (as when they span two bands).
- A/B back to a setting saved with demodulation off keeps the current mode, with that setting's bandwidth.
- `record --output` with a folder that doesn't exist yet records to a hidden `.flac` file in it.

## [0.4.0] - 2026-10-19

A C/N meter, FLAC recordings that keep up at the radio's full rate, DMR from co-channel repeaters and radios in direct
mode, SSTV pictures joined under way, and no stall at a mode's first use: the work of 2026-10-15 and 2026-10-16 since
0.3.0, in daily use since.

### Added

- `demod sstv off` stops the SSTV decoder and keeps the mode it rides on; `demod <mode>` says when SSTV stays on.
- A wheel built past a release says which commit it is, in the Stats panel's title and `tsdr --version`
  (`0.4.0+N.gHASH`: N commits past v0.4.0; `.dirty` with uncommitted changes).
- `config --flac-level 0-8` sets the recordings' FLAC compression (1 by default; remembered). Higher levels save a
  little space for much more CPU (level 5: 9 % smaller, twice the CPU).

### Changed

- **The meter reads C/N**: the tuned channel's power over the noise in its bandwidth, the noise taken from the band's
  floor (the 10th percentile of the band's power averaged over 1 s, so neighbors and a station's skirts don't count as
  noise), with peak-detector ballistics (a higher reading at once, a lower one with a 0.5 s time constant). On a 106.7
  MHz FM station at gain 35, 25, 15 and 5 it reads 54.7, 41.2, 34.5 and 27.8 dB within about 1 dB (before: 47.6, 43.6,
  39.4 and 39.2, jumping about 18 dB); a 30 dB C/N signal beside a station 20 dB stronger reads 29.8 dB (before:
  17.5).
- **No stall the first time a mode is used after an install**: tsdr compiles its numba kernels in a background process
  at the lowest priority, about half a minute of one core once per install (the first DMR use took 4.07 s, now 0.06 s;
  SEARCH's first frames 0.32 s, now 0.01 s; the first spectrum 0.40 s, now none).
- Recalling a memory, a band-stack slot or A/B applies all its stored settings, whatever the current mode (a recall in
  the mode already in use kept the current DMR timeslot or NFM deviation).
- Audio from a digital codec (DMR, TETRA, DAB) is never denoised: it holds no receiver noise for RNNoise to take off
  (the Stats panel reads `off (digital)`).
- Starting SEARCH keeps the mode's saved tuning step, and the tuner shows SEARCH's grid while it runs; the squelch kept
  while demodulation is off is saved across restarts. Console completion offers an optional argument's choices beside
  the flags, and `demod` offers `off` only after a decoder.
- `record --output` no longer replaces an existing file: the recording takes the next free name (`-2`, ...), as
  automatic names do, and the start message says so. An `--output` that is an existing directory gets an automatic
  name in it.
- **Recordings are FLAC files** (`.flac`, 16-bit I and Q), written by the system's libFLAC (Debian and Ubuntu:
  `sudo apt install flac`, which brings your release's libFLAC; macOS: `brew install flac`). The true sample rate,
  center frequency, gain and device are tags in the file (FLAC's own header can't hold most radio rates: other
  programs read 16 MS/s there as 16 kHz). An 8-bit radio's samples are kept exactly, in about the space the old
  `.cu8.zst` files took. `record --format` is gone, and an `--output` without `.flac` gets it. `add --type iq-file`
  plays a FLAC recording as it decodes it, at the rate in its tags; the older `.cu8.zst` and `.cf32.zst` recordings
  still play.

### Fixed

- Recording at high sample rates fell behind: zstd took more than a whole core at 16 MS/s, on the thread that also
  feeds the audio and the spectrum, and saved 8 % of the space on float samples. FLAC runs on a thread of its own and
  takes about a quarter of a core at 16 MS/s, with files about 30 % smaller than zstd's (21 bits per complex sample on
  a 12-bit radio's signals, against 31).
- `record --sr` below the capture's rate recorded the band around the LO, so with an LO offset or in free tuning it
  left out the channel being listened to. It records the band centered on the dial (where the dial was at the
  start), and the file name's `freq=` is that center. A rate that doesn't divide the capture's barely filtered: from
  2.4 MS/s to 44.1 kS/s, a signal 100 kHz off the dial came through at full strength and half the samples were zero.
- SSTV: a picture joined while tuned low locks on its syncs instead of its black porches (six recordings joined 40 % in
  at -200 to +200 Hz: 72 of 72 right, 38 before; 22 modes at 10 mistunes: 220 of 220, 185 before), and APRS, RTTY and
  PSK31 no longer start false pictures; looking for a picture takes about half the CPU, its buffer held near 5.5 s.
- DMR: a second repeater on the same frequency is heard (each lock learns its own color code, shown in the DMR panel;
  one with another color code played 60 ms in every 360 ms, or nothing with both slots busy); a radio in direct mode is
  heard far more of the time (52-70 of 72 bursts in tests, 0-58 before); a fade that takes both slots' A syncs no longer
  cuts 3-8 bursts from each call; the slicer measures its levels from each sync.
- A damaged voice model makes VSQ unavailable whichever part of the file is damaged (none of 46,674 one-byte damages
  to its headers gets through); a hand-edited infinite step, or an infinite or out-of-range frequency, is refused;
  memories and preferences saved in another encoding read, keeping their other entries; a setting left queued when a
  device stops no longer overrides the current ones at the next start.
- Stopping a recording could crash tsdr: the recording was closed from the console while it was still being
  written. A stage the configuration drops is now closed by the processing thread between batches, also when a stop
  gives up waiting for that thread. Two recordings started within the same minute got one name, and the one that
  finished last replaced the other. Names now carry the second (and a rate like 44.1 kHz whole), each recording
  writes its own file, and a finished recording never replaces a file already there: it takes the next free name,
  which the "recording finished" notice shows (also after `record stop`, and when finishing fails). Quitting, or
  removing the device, finalizes a recording still running (it was left as a `.partial` file).

### Known issues

- FT8/FT4 decode nothing after a pause until the mode is picked again.
- ADS-B and DAB keep their capture rate after a sample-rate change.

## [0.3.0] - 2026-10-16

SEARCH and its voice squelch, DMR's two timeslots, SSTV on any mode's audio, new keys and a readable spectrum: the work
of 2026-10-12 to 2026-10-15 that has been in daily use since.

### Added

- **SEARCH** (`/`, the `search` command) finds activity within the capture and stops on it, holding while the squelch is
  open and for the hold time after (2 s). Edges at the dial (`{` / `}`) and a shaded range; a trigger 3 dB above the
  squelch, or set by hand (`TR`); lockouts for the session (`x`, `Ctrl+X` unlocks; the tuner and `search` list them) or
  lasting ones as memories; `[` / `]` move a running SEARCH on. Its grid follows the tuning step, never finer than 1 kHz
  or an FFT bin nor coarser than the channel; it jumps on a channel's power averaged over 0.1 s (with the noise 1 dB
  under the squelch line it spent 95 % of its time on silent channels in NFM, now none) and stops only on a signal's
  center; decoder modes get a level squelch.
- **VSQ**, a voice squelch for SEARCH (`v`, `search --vsq`): a small neural network, trained on real over-the-air audio,
  lets SEARCH leave a transmission with no speech by 3 s (5 s for a quiet carrier); a short squelch fade doesn't end a
  transmission.
- **DMR**: hear TS1, TS2, the first call (auto) or both (TS1 left, TS2 right): `t` / `T`, `demod dmr --slot`. Calls
  followed through a late entry or a missed sync in both slots (both could go silent for the rest of a call in 5 of the
  6 ways the slots' superframes align); repeaters off frequency (one ~450 Hz off: 351 of 357 frames without a bit error,
  53 before); bursts taken by timing checked; the speech level set per call as the reference decoders do, checked
  against mbelib; a matched filter and a symbol constellation.
- **SSTV** decodes the current mode's audio (NFM on 2 m, USB on HF) instead of switching to USB; joins a picture already
  under way from its line syncs and takes the mistune off; a picture ends with its sender, survives fades and lies
  straight on a line fitted to its syncs (the next picture starts from its VIS 24 of 24 times at 6 and 12 dB SNR, 6-8
  before).
- New keys: `f` types a frequency on the status line (line editing, its own history, k/M/G suffixes); `D` picks a
  decoder; `?` lists the keys; Space pauses and resumes the radio instead of stopping it.
- `[` / `]` jump between signals and memories within the captured band (in free tuning they never move the LO).
- A dB grid with labels on the spectrum, the squelch (`SQ`), hysteresis (`HY`) and trigger (`TR`) lines, a color key for
  the waterfall, and a cold-to-hot waterfall colormap.
- Each mode keeps its own tuning step, chosen from steps that fit the mode and remembered across restarts.
- ADS-B and DAB decode at the radio's own capture rate.
- NFM filters CTCSS tones out of the audio (they carried 85-98 % of its power on local repeaters; now 57 dB down). WFM
  plays stereo at the mono level (it was 6 dB quieter), detects the pilot against the guard band's noise, keeps the 38
  kHz carrier in phase, and remembers its de-emphasis setting.
- `tsdr.log` keeps the last five logs.
- The voice detector's training data (MUSAN noise) is credited in ACKNOWLEDGMENTS.md.

### Changed

- The squelch opens at its line and closes 3 dB under it, and logs each change; `u` / `U` move it 1 dB a press; it is
  kept across demodulator changes and across turning demodulation off and on.
- The mouse wheel tunes one tuning step, up for up; another demodulator starts at its own bandwidth, and a fixed-width
  decoder leaves the bandwidth setting alone.
- The denoiser passes WFM through while its pilot is unlocked. OpenBLAS runs on one thread (the voice detector's matrix
  products woke eleven spinning threads).

### Fixed

- A started device comes into view when the focused one is stopped; a SoapySDR stream starts on its first read, after
  the radio is tuned (the Airspy stopped streaming otherwise); a failed wheel tune shows an error instead of ending the
  app.
- A huge typed frequency, or an LO at or below 0 Hz, is refused instead of ending the app; a damaged voice model makes
  VSQ unavailable instead of ending the app; a history file that isn't UTF-8 still reads; settings changed while a
  device is stopped reach the processing stages when it starts.
- The polyphase resampler (ADS-B and DAB rate conversion) meets the newest sample with each branch's first tap; DMR
  counts continuation bursts per timeslot.

### Known issues

- SSTV: a picture joined while tuned more than about 100 Hz low can lock on its black porches; APRS, RTTY or PSK31
  can start a false picture.
- DMR: a second repeater on the same frequency goes unheard; a radio in direct mode is heard only part of the time;
  a memory recalled while in DMR keeps the current timeslot.
- FT8/FT4 decode nothing after a pause until the mode is picked again.
- ADS-B and DAB keep their capture rate after a sample-rate change.
- The first use of a mode after an install pauses for 1-4 s while its code compiles.

## [0.2.0] - 2026-10-15

The first release of the fork: fixes and enhancements made while using TSDR with a PlutoSDR and an Airspy on Linux.

### Added

- The version is shown in the Stats panel's title (`Stats (TSDR v0.2.0)`), and `tsdr --version` prints it.
- SoapySDR radios use their real limits: the driver's frequency range, its fixed sample rates (such as the Airspy's) and
  its gain step. ([#6](https://github.com/floens/tsdr/pull/6))
- Lost samples are reported: driver overflows are counted and logged, and a warning suggests a lower rate when a radio
  delivers well below the rate asked for. ([#6](https://github.com/floens/tsdr/pull/6))
- SoapySDR streams are read on a native thread, so pauses in Python can't drop radio samples, and holding a tuning key
  loses nothing. ([#8](https://github.com/floens/tsdr/pull/8))
- Zero-IF radios (PlutoSDR, HackRF and similar) keep the LO beside the demodulated channel instead of on it (on a Pluto+
  on UHF the channel at the LO was 7.5-9.7 dB noisier), keeping the DC spike, LO leakage and near-DC intermod out of
  what you hear: `o` / `O` put it below or above the dial, `config --lo-offset` and `--lo-offset-size` set it; a
  fixed-width decoder's own width sizes the offset. ([#9](https://github.com/floens/tsdr/pull/9))
- The Pluto's analog filter follows the sample rate (0.8 x) instead of staying at 18 MHz, so strong signals outside the
  span no longer overload the converter (at 2 MS/s and gain 40, a tone a few MHz outside the span overloaded it from -35
  dBm; now not up to -20 dBm, and aliases are 24 dB lower): `config --analog-filter`. The Stats panel shows the LO and
  the filter's width. ([#9](https://github.com/floens/tsdr/pull/9))

### Fixed

- No phantom signals while tuning: strong stations elsewhere in the capture no longer fold onto the tuned channel (at 10
  MS/s they were rejected by 0.4 dB; now by at least 81 dB). The audio demodulators and the protocol decoders decimate
  in stages; the frequency shift's rotator comes from a table. ([#7](https://github.com/floens/tsdr/pull/7))
- WSJT modes (FT8/FT4) demodulate the upper sideband only. ([#7](https://github.com/floens/tsdr/pull/7))
- Clean audio on Linux with the TUI running: PulseAudio and WASAPI get a real device buffer, and writes are paced by the
  room the device reports, not a clock estimate: about 385 dropouts a minute down to none (tested to 10 MS/s); the
  underrun counter counts real underruns. ([#3](https://github.com/floens/tsdr/pull/3))
- Garbage-collection pauses that stopped every thread for about 120 ms, dropping radio samples at high sample rates, are
  kept short (a PlutoSDR at 10 MS/s delivered 9.80 MS/s in the TUI, now 10.00); the tuner's device line is repainted
  only when it changes. ([#5](https://github.com/floens/tsdr/pull/5))
- Kitty no longer crashes (SIGBUS) in image mode, and frames no longer pile up in `/dev/shm`: each frame gets its own
  shared-memory object. ([#4](https://github.com/floens/tsdr/pull/4))
- Everyday glitches ([#2](https://github.com/floens/tsdr/pull/2)):
  - after holding a tuning key the radio could stay on a different frequency (or filter width) than the dial showed;
  - an out-of-range keyboard shortcut exited the app;
  - a radio that failed to open showed as running;
  - click-to-tune landed on whole megahertz with coarse steps (clicks now snap to the mode's channel raster);
  - `demod wfm` was rejected (modes were case-sensitive).
- A steady spectrum when zoomed or offset: each column averages the FFT bins it covers instead of showing one (one zoom
  step: 7.4 dB of jitter between columns and up to 9.5 dB high, now 2.0 dB of jitter).
  ([#10](https://github.com/floens/tsdr/pull/10))
- After a click on a panel, `` ` `` opened the console but the keys didn't reach it; a change made by the automatic gain
  could leave the display on the old settings. ([#11](https://github.com/floens/tsdr/pull/11))

### Documentation

- README rewritten for this release; [PRs.md](PRs.md) holds the pull requests offered upstream; this changelog.
