"""Where a P25 site's capture goes (DESIGN-M4c section 5, 5.1): the center at the rate as it is, the LO kept off the
channels on a radio whose LO shows; `p25 fit`'s rate raised only, a listed rate or a whole MS/s, never past the maximum;
the bands. The cases are the design's own, on PA-STARNet's real site 1-52 where it names one."""

import random

import pytest

from tsdr.radio.decoders.p25 import placement

# PA-STARNet 1-52 (Harrisburg RCSOB): control 856.1625; the other channels of its 800 MHz band
CC = 856_162_500
SITE = (CC, 856_887_500, 859_137_500, 854_662_500)


def test_the_need_keeps_the_lo_clear_on_a_radio_whose_lo_shows():
    # section 12.8 (the owner): 6 MS/s with the LO clear on the Pluto+ (5.083 needed), 5 where it doesn't show (4.986)
    need, center = placement.need(CC, SITE, zero_if=True)
    assert need == pytest.approx(5_083_000, abs=1_000) and center % 12_500 == 6_250
    assert all(abs(center - f) >= placement.LO_CLEAR_HZ for f in SITE)
    assert placement.fit_rate(need, 2.4e6, None, 16e6) == (6e6, None)
    other, _ = placement.need(CC, SITE, zero_if=False)
    assert other == pytest.approx(4_986_000, abs=1_000)
    assert placement.fit_rate(other, 2.4e6, None, 16e6) == (5e6, None)


def test_the_center_holds_the_most_channels_with_the_lo_clear():
    held = placement.center(CC, SITE, 6e6, zero_if=True)
    assert (
        held is not None and held.held == tuple(sorted(SITE)) and not held.outside and held.lo_clear
    )
    narrow = placement.center(CC, SITE, 2.4e6, zero_if=True)
    assert narrow is not None and CC in narrow.held and narrow.outside and narrow.lo_clear
    # on a radio whose LO doesn't show: the 6.25 kHz point nearest the held channels' middle (12.2)
    plain = placement.center(CC, SITE, 6e6, zero_if=False)
    assert plain is not None and plain.center == 856_900_000.0
    # a capture narrower than a channel holds nothing: refused
    assert placement.center(CC, SITE, 12e3, zero_if=False) is None


def test_fit_rate_follows_the_owners_rules():
    # never lowered
    assert placement.fit_rate(2e6, 10e6, (2.5e6, 10e6), None) == (10e6, None)
    # a list: the lowest listed rate at or above the need, under 1 MS/s too; else the highest (no setting applies)
    assert placement.fit_rate(3e6, 2.5e6, (2.5e6, 10e6), 6e6) == (10e6, None)
    spy = (0.3125e6, 0.625e6, 1.25e6, 2.5e6)
    assert placement.fit_rate(0.5e6, 0.3125e6, spy, None) == (0.625e6, None)
    assert placement.fit_rate(4e6, 0.3125e6, spy, None) == (2.5e6, "the device's highest rate")
    # no list: a whole MS/s up to the setting, the setting itself when the whole rate is above it; no setting: as is
    assert placement.fit_rate(5.321e6, 2.4e6, None, 16e6) == (6e6, None)
    assert placement.fit_rate(2.2e6, 1e6, None, 2.4e6) == (2.4e6, None)
    assert placement.fit_rate(20e6, 2.4e6, None, 16e6) == (16e6, "max_sample_rate")
    assert placement.fit_rate(5e6, 2.4e6, None, None) == (2.4e6, "no max_sample_rate")


def test_the_bands():
    assert [placement.band_of(f) for f in (154e6, 453e6, 770e6, 851e6, 935e6)] == [
        "VHF",
        "UHF",
        "700",
        "800",
        "900",
    ]
    assert placement.band_of(46.5e6) is None and placement.band_of(880e6) is None
    # another band's channels stay outside, apart
    placed = placement.center(CC, (*SITE, 154_257_500), 6e6, zero_if=True)
    assert (
        placed is not None
        and placed.other_band == (154_257_500,)
        and 154_257_500 not in placed.outside
    )


def test_held_most_counts_what_the_center_holds():
    # the systems view's "would hold" (DESIGN-M4c section 7) is the center's count, found without its search of the
    # grid: equal on the real site, and on sites whose channels sit on the raster where a point's reach ends
    for rate in (12e3, 1e6, 2.4e6, 2.5e6, 6e6, 10e6):
        for zero_if in (False, True):
            placed = placement.center(CC, SITE, rate, zero_if)
            want = (
                None
                if placed is None
                else (len(placed.held), len(placed.held) + len(placed.outside))
            )
            assert placement.held_most(CC, SITE, rate, zero_if) == want
    rng = random.Random(5)
    for _ in range(2_000):
        base = 851_000_000 + 6_250 * rng.randrange(1_000)
        channels = [base + 6_250 * rng.randrange(400) for _ in range(rng.randint(1, 30))]
        channels.append(160_000_000)  # another band's: never counted
        dial, rate, zero_if = channels[0], rng.choice((1e6, 2.4e6, 2.5e6)), rng.random() < 0.5
        placed = placement.center(dial, channels, rate, zero_if)
        want = (
            None if placed is None else (len(placed.held), len(placed.held) + len(placed.outside))
        )
        assert placement.held_most(dial, channels, rate, zero_if) == want
