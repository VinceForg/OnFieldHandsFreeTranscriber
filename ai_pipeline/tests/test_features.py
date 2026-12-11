import numpy as np

from kws.config import FeatureConfig
from kws.features import FeatureExtractor, FeatureQuant, calibrate_feature_quant, hann_q15, melfb_q16

CFG = FeatureConfig()


def test_frame_count_is_49():
    fx = FeatureExtractor()
    assert fx.log_mel(np.zeros(16000, np.int16)).shape == (49, 32)
    assert CFG.n_frames == 49


def test_rom_ranges_fit_their_widths():
    w = hann_q15(CFG)
    assert w.min() >= 0 and w.max() < 2**15 and len(w) == 512
    fb = melfb_q16(CFG)
    assert fb.shape == (32, 257) and fb.min() >= 0 and fb.max() < 2**16


def test_each_fft_bin_feeds_at_most_two_mel_bands():
    # RTL relies on this: stream bins, update <= 2 accumulators per bin.
    assert ((melfb_q16(CFG) > 0).sum(axis=0) <= 2).all()


def test_every_mel_band_has_weight():
    assert (melfb_q16(CFG).sum(axis=1) > 0).all()


def test_tone_peaks_in_right_band():
    fx = FeatureExtractor()
    t = np.arange(16000) / 16000
    lo = fx.log_mel((8000 * np.sin(2 * np.pi * 300 * t)).astype(np.int16)).mean(0)
    hi = fx.log_mel((8000 * np.sin(2 * np.pi * 4000 * t)).astype(np.int16)).mean(0)
    assert np.argmax(lo) < np.argmax(hi)


def test_quantize_power_of_two_scale_and_clamp():
    fq = FeatureQuant(offset=1.0, shift=3)
    q = fq.quantize(np.array([1.0, 1.125, 1.0 + 200, 1.0 - 200, 1.0 + 1 / 16]))
    assert q.tolist() == [0, 1, 127, -128, 1]  # 0.5 rounds up
    assert np.allclose(fq.dequantize(np.array([8], np.int8)), 2.0)


def test_calibration_uses_range():
    rng = np.random.default_rng(0)
    L = rng.uniform(-20, 5, 100000)
    fq = calibrate_feature_quant(L)
    q = fq.quantize(L)
    assert (np.abs(q.astype(int)) >= 127).mean() < 0.01  # almost nothing clipped
    assert int(q.max()) - int(q.min()) > 120                     # but the int8 range is used
    assert (fq.offset * (1 << fq.shift)).is_integer()  # offset exact in RTL
