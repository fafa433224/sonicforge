import math

import numpy as np
import pytest

from sonicforge.core import dsp
from sonicforge.core.fx import compress, delay, limit, make_ir, reverb
from sonicforge.core.util import make_rng, normalize, resample_fft, samples


def test_oscillators_shape_and_range():
    sr = 22050
    n = 2048
    for osc in (dsp.sine, dsp.saw, dsp.square, dsp.triangle):
        y = osc(220.0, n, sr)
        assert y.shape == (n,)
        assert np.all(np.isfinite(y))
        assert float(np.max(np.abs(y))) <= 1.5
    y = dsp.pulse(220.0, n, sr, 0.3)
    assert y.shape == (n,)
    assert np.all(np.isfinite(y))


def test_oscillators_accept_scalar_and_array_frequency():
    sr = 8000
    n = 512
    f = np.linspace(200, 400, n)
    for osc in (dsp.sine, dsp.saw, dsp.square, dsp.triangle):
        y = osc(f, n, sr)
        assert y.shape == (n,)
        assert np.all(np.isfinite(y))


def test_polyblep_scalar_dt_regression():
    # Regression: scalar dt used to break _polyblep with a 0-d array.
    y = dsp.saw(220.0, 1000, 22050)
    assert np.all(np.isfinite(y))
    assert float(np.max(np.abs(y))) > 0.5


def test_noise_colours():
    sr = 22050
    n = 4096
    for colour in ("white", "pink", "brown", "blue", "violet"):
        y = dsp.noise(n, colour, make_rng(4, colour), 4)
        assert y.shape == (n,)
        assert np.all(np.isfinite(y))
        assert float(np.max(np.abs(y))) <= 1.0 + 1e-6
    with pytest.raises(ValueError):
        dsp.noise(n, "green")


def test_adsr_endpoints_and_shape():
    n = 4000
    env = dsp.adsr(n, 8000, a=0.01, d=0.05, s=0.6, r=0.1)
    assert env.shape == (n,)
    assert env[0] <= 1e-6
    assert env[-1] <= 1e-6
    assert float(np.max(env)) <= 1.0 + 1e-6
    # A very short note still ends at zero.
    env2 = dsp.adsr(10, 8000, a=0.01, d=0.05, s=0.6, r=0.1)
    assert env2.shape == (10,)
    assert env2[-1] <= 1e-6


def test_lfo_shapes():
    n = 1000
    for shape in ("sine", "tri", "saw", "square", "random"):
        y = dsp.lfo(n, 1000, 5.0, shape, seed=2)
        assert y.shape == (n,)
        assert np.all(np.isfinite(y))


def test_filters_are_stable_and_shape_preserving():
    sr = 22050
    rng = make_rng(3)
    x = rng.standard_normal(4096)
    for fn in (dsp.lowpass, dsp.highpass, dsp.bandpass, dsp.notch):
        y = fn(x, sr, 1200.0, 0.9)
        assert y.shape == x.shape
        assert np.all(np.isfinite(y))
    y = dsp.peaking(x, sr, 1000.0, 3.0, 1.0)
    assert np.all(np.isfinite(y))
    y = dsp.low_shelf(x, sr, 200.0, 3.0)
    assert np.all(np.isfinite(y))
    y = dsp.high_shelf(x, sr, 5000.0, -3.0)
    assert np.all(np.isfinite(y))


def test_lowpass_removes_high_frequency_energy():
    sr = 22050
    n = 8192
    rng = make_rng(5)
    white = rng.standard_normal(n)
    low = dsp.lowpass(white, sr, 300.0, 0.7)
    # High-frequency band energy must drop substantially.
    spec_white = np.abs(np.fft.rfft(white))
    spec_low = np.abs(np.fft.rfft(low))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    hi = freqs > 5000
    assert np.sum(spec_low[hi] ** 2) < 0.05 * np.sum(spec_white[hi] ** 2)


def test_sweep_filter_matches_length_and_stereo():
    sr = 16000
    rng = make_rng(6)
    x = rng.standard_normal((4096, 2))
    y = dsp.sweep_filter(x, sr, 200, 4000, "bandpass", 1.0, block=256)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


def test_waveshaper_and_drive():
    x = np.linspace(-2, 2, 1000)
    for kind in ("tanh", "tube", "hard", "fold"):
        y = dsp.drive(x, 2.0, kind)
        assert y.shape == x.shape
        assert np.all(np.isfinite(y))
    y = dsp.soft_clip(x)
    assert float(np.max(np.abs(y))) <= 1.0 + 1e-6
    assert np.all(np.isfinite(dsp.dc_block(x, 8000)))


def test_resample_fft_length_and_amplitude():
    sr = 48000
    n = 4800
    t = np.arange(n) / sr
    x = np.sin(2 * math.pi * 440 * t)
    y = resample_fft(x, 44100, 48000)
    assert len(y) == int(math.ceil(n * 44100 / 48000))
    assert abs(float(np.max(np.abs(y))) - 1.0) < 0.05


def test_limiter_caps_peak():
    sr = 22050
    rng = make_rng(7)
    x = rng.standard_normal((20000, 2)) * 3
    y = limit(x, sr, 0.95)
    assert float(np.max(np.abs(y))) <= 0.95 + 1e-4


def test_compressor_is_finite():
    sr = 22050
    rng = make_rng(8)
    x = rng.standard_normal((20000, 2))
    y = compress(x, sr, -24, 4, 0.005, 0.1)
    assert np.all(np.isfinite(y))
    assert y.shape == x.shape


def test_reverb_ir_and_convolution():
    sr = 22050
    ir = make_ir(sr, "hall", decay=1.0, seed=1)
    assert ir.ndim == 2 and ir.shape[1] == 2
    assert float(np.sum(ir * ir)) > 0
    rng = make_rng(9)
    x = rng.standard_normal((16000, 2)) * 0.1
    y = reverb(x, sr, "plate", 0.3, seed=2)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


def test_delay_stereo_and_chorus():
    sr = 22050
    rng = make_rng(10)
    x = rng.standard_normal((8000, 2))
    y = delay(x, sr, 0.2, 0.3, 0.2)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))
    from sonicforge.core.fx import chorus, flanger, stereo_width
    assert chorus(x, sr, 0.4, 2.0, 0.3, 2, 3).shape == x.shape
    assert flanger(x, sr, 0.2, 1.5, 0.3, 0.2).shape == x.shape
    assert stereo_width(x, 0.5).shape == x.shape
