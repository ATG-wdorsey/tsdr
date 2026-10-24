"""View resolution: the (center, span) every render and device view request
uses, clamped against the device's displayable band."""

import pytest

from tsdr.core.sdr.config import MIN_SPECTRUM_SPAN_HZ, DeviceConfig
from tsdr.core.sdr.device_context import DeviceState
from tsdr.core.sdr.engine import SDREngine
from tsdr.core.sdr.spectrum_view import adjusted_span, full_view_range, resolve_view
from tsdr.devices import MockParams
from tsdr.devices.base import DeviceCapabilities


def _caps(*, provides_spectrum: bool = False, frequency_range=None) -> DeviceCapabilities:
    return DeviceCapabilities(
        frequency_range=frequency_range,
        frequency_controllable=True,
        sample_rates=None,
        gain_supported=False,
        gain_range=(0.0, 0.0),
        gain_step=1.0,
        gain_unit="dB",
        bias_tee_supported=False,
        provides_spectrum=provides_spectrum,
    )


def test_defaults_give_full_iq_band():
    config = DeviceConfig(tuned_frequency=100e6, center_frequency=100e6, sample_rate=2.4e6)
    assert resolve_view(config, None) == (100e6, 2.4e6)


def test_span_set_center_tracks_dial():
    config = DeviceConfig(
        tuned_frequency=100e6, center_frequency=100e6, sample_rate=2.4e6, spectrum_span=200e3
    )
    assert resolve_view(config, None) == (100e6, 200e3)


def test_center_clamped_to_band_edges():
    config = DeviceConfig(
        tuned_frequency=100e6,
        center_frequency=100e6,
        tuning_mode="free",
        sample_rate=2.4e6,
        spectrum_span=200e3,
        spectrum_center=200e6,
    )
    center, span = resolve_view(config, None)
    assert span == 200e3
    assert center == 100e6 + 2.4e6 / 2 - 100e3  # upper edge minus half span


def test_center_mode_ignores_view_pan():
    # A pinned view would hide every tune in center mode; panning only
    # applies in free mode.
    config = DeviceConfig(
        tuned_frequency=100e6,
        center_frequency=100e6,
        tuning_mode="center",
        sample_rate=2.4e6,
        spectrum_span=200e3,
        spectrum_center=100.5e6,
    )
    assert resolve_view(config, None) == (100e6, 200e3)


def test_span_wider_than_band_clamps_to_full():
    config = DeviceConfig(
        tuned_frequency=100e6, center_frequency=100e6, sample_rate=2.4e6, spectrum_span=10e6
    )
    assert resolve_view(config, None) == (100e6, 2.4e6)


def test_provides_spectrum_uses_capability_range():
    caps = _caps(provides_spectrum=True, frequency_range=(0.0, 30e6))
    config = DeviceConfig(tuned_frequency=7.1e6, center_frequency=7.1e6, sample_rate=12_000.0)
    assert full_view_range(config, caps) == (0.0, 30e6)
    center, span = resolve_view(config, caps)
    assert span == 30e6
    assert center == 15e6  # full-band view centers the band, not the 12 kHz dial


def test_provides_spectrum_zoomed_view_tracks_dial():
    caps = _caps(provides_spectrum=True, frequency_range=(0.0, 30e6))
    config = DeviceConfig(
        tuned_frequency=7.1e6, center_frequency=7.1e6, sample_rate=12_000.0, spectrum_span=100e3
    )
    assert resolve_view(config, caps) == (7.1e6, 100e3)


def test_non_spectrum_device_ignores_capability_range():
    caps = _caps(provides_spectrum=False, frequency_range=(24e6, 1.7e9))
    config = DeviceConfig(tuned_frequency=100e6, center_frequency=100e6, sample_rate=2.4e6)
    assert full_view_range(config, caps) == (100e6 - 1.2e6, 100e6 + 1.2e6)


def test_adjusted_span_steps_down_by_1_5():
    config = DeviceConfig(tuned_frequency=100e6, center_frequency=100e6, sample_rate=2.4e6)
    assert adjusted_span(config, None, 1) == 2.4e6 / 1.5


def test_adjusted_span_returns_none_at_full():
    config = DeviceConfig(
        tuned_frequency=100e6, center_frequency=100e6, sample_rate=2.4e6, spectrum_span=2e6
    )
    assert adjusted_span(config, None, -1) is None


def test_adjusted_span_floors_at_min():
    config = DeviceConfig(
        tuned_frequency=100e6,
        center_frequency=100e6,
        sample_rate=2.4e6,
        spectrum_span=MIN_SPECTRUM_SPAN_HZ,
    )
    assert adjusted_span(config, None, 1) == MIN_SPECTRUM_SPAN_HZ


@pytest.fixture
def engine():
    engine = SDREngine()
    yield engine
    for context in engine.devices.values():
        context.state = DeviceState.STOPPED
    engine.shutdown(timeout=2.0)


def test_a_new_span_keeps_the_dial_where_it_is_in_a_panned_view(engine):
    # Q148, the owner's view: free tuning, the dial at 858.4875 MHz in a 12 MS/s capture at 856 MHz, a pan left from
    # earlier. Each zoom narrowed about the pan; the 7th lost the dial. Every span change goes through the engine: a
    # zoom key, the mouse, `config --span` (the owner: a typed span is a zoom too).
    engine.add_device(
        "radio",
        "mock",
        MockParams(),
        DeviceConfig(
            sample_rate=12e6,
            tuned_frequency=858_487_500.0,
            center_frequency=856e6,
            tuning_mode="free",
            spectrum_span=9e6,
            spectrum_center=857e6,
        ),
    )
    context = engine.devices["radio"]
    caps = context.device.capabilities

    def where() -> float:
        center, span = resolve_view(context.config, caps)
        return (context.config.tuned_frequency - (center - span / 2)) / span

    on_screen = where()
    for _ in range(10):
        engine.update_device_config("radio", spectrum_span=adjusted_span(context.config, caps, 1))
        assert where() == pytest.approx(on_screen)
    engine.update_device_config("radio", spectrum_span=200e3)
    assert where() == pytest.approx(on_screen)
    # a dial move and a span in one change: the new dial keeps its place, as if tuned first (R111-1)
    center, span = resolve_view(context.config, caps)
    new_dial = center - 0.3 * span
    engine.update_device_config("radio", tuned_frequency=new_dial, spectrum_span=100e3)
    assert where() == pytest.approx(0.2)
    engine.update_device_config("radio", spectrum_span=1e6, spectrum_center=858.4e6)
    assert context.config.spectrum_center == 858.4e6  # a center given with the span wins
    # The full band has no pan: zoomed out to it, a pan set there, or a lower sample rate making the span the band.
    engine.update_device_config("radio", spectrum_span=None)
    assert context.config.spectrum_center is None
    engine.update_device_config("radio", spectrum_center=857e6)
    assert context.config.spectrum_center is None
    engine.update_device_config("radio", spectrum_span=6e6, spectrum_center=857e6)
    engine.update_device_config("radio", sample_rate=4e6)
    assert context.config.spectrum_center is None
    # A view as wide as the band is the full band: an earlier version's save with such a span and a pan, then a zoom,
    # stays on the dial (R111-2).
    engine.add_device(
        "older",
        "mock",
        MockParams(),
        DeviceConfig(
            sample_rate=4e6,
            tuned_frequency=100.5e6,
            center_frequency=100e6,
            tuning_mode="free",
            spectrum_span=6e6,
            spectrum_center=99.5e6,
        ),
    )
    older = engine.devices["older"]
    engine.update_device_config(
        "older", spectrum_span=adjusted_span(older.config, older.device.capabilities, 1)
    )
    assert older.config.spectrum_center is None


def test_track_dial_view_follows_tuned_not_center():
    config = DeviceConfig(
        tuned_frequency=100.5e6,
        center_frequency=100e6,
        sample_rate=2.4e6,
        spectrum_span=200e3,
    )
    assert resolve_view(config, None) == (100.5e6, 200e3)


def test_center_mode_lo_offset_crops_band_around_dial():
    # LO 50 kHz below the dial: the band is cropped by 2x the offset so the
    # dial stays at the center of the full view.
    config = DeviceConfig(tuned_frequency=100e6, center_frequency=100e6 - 50e3, sample_rate=1e6)
    assert full_view_range(config, None) == (100e6 - 450e3, 100e6 + 450e3)
    assert resolve_view(config, None) == (100e6, 900e3)


def test_free_mode_shows_whole_capture_despite_offset():
    config = DeviceConfig(
        tuned_frequency=100e6,
        center_frequency=100e6 - 50e3,
        tuning_mode="free",
        sample_rate=1e6,
    )
    assert full_view_range(config, None) == (100e6 - 550e3, 100e6 + 450e3)


def test_fixed_capture_is_not_cropped_in_center_mode():
    # An IQ file can't move its capture; the dial roams inside it.
    caps = DeviceCapabilities(
        frequency_range=None,
        frequency_controllable=False,
        sample_rates=None,
        gain_supported=False,
        gain_range=(0.0, 0.0),
        gain_step=1.0,
        gain_unit="dB",
        bias_tee_supported=False,
    )
    config = DeviceConfig(tuned_frequency=100.2e6, center_frequency=100e6, sample_rate=1e6)
    assert full_view_range(config, caps) == (99.5e6, 100.5e6)
