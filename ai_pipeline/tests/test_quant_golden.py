import numpy as np
import pytest

from kws.config import TriggerConfig
from kws.features import FeatureExtractor, FeatureQuant
from kws.golden import (TriggerFSM, conv3x3_acc, forward_float, forward_int, keyword_margin, maxpool2,
                        quantize_params, random_float_params)
from kws.quant import quantize_multiplier, requantize


@pytest.mark.parametrize("real", [1e-6, 3.3e-4, 0.0123, 0.5, 0.99999, 1.7])
def test_multiplier_precision(real):
    M, S = quantize_multiplier(real, 15)
    assert 2**14 <= M < 2**15
    assert abs(M * 2.0 ** -S - real) / real < 2**-14


def test_requant_rounds_half_up_and_clamps():
    M, S = np.array([1 << 14]), np.array([15])  # multiplier exactly 0.5
    acc = np.array([[0], [1], [2], [3], [-3], [1000]])
    out = requantize(acc, M, S).ravel().tolist()
    assert out == [0, 1, 1, 2, 0, 127]  # 0.5->1, 1.5->2, negatives clamp to 0 (ReLU)


def test_conv_matches_naive_loops():
    rng = np.random.default_rng(0)
    x = rng.integers(-128, 128, (5, 4, 3)).astype(np.int8)
    w = rng.integers(-127, 128, (2, 3, 3, 3)).astype(np.int8)
    b = rng.integers(-1000, 1000, 2).astype(np.int32)
    acc = conv3x3_acc(x, w, b)
    for y in range(5):
        for xx in range(4):
            for co in range(2):
                s = int(b[co])
                for ci in range(3):
                    for ky in range(3):
                        for kx in range(3):
                            yy, xi = y + ky - 1, xx + kx - 1
                            if 0 <= yy < 5 and 0 <= xi < 4:
                                s += int(w[co, ci, ky, kx]) * int(x[yy, xi, ci])
                assert acc[y, xx, co] == s


def test_maxpool_floor_on_odd_size():
    x = np.arange(5 * 3 * 1).reshape(5, 3, 1)
    p = maxpool2(x)
    assert p.shape == (2, 1, 1) and p[0, 0, 0] == 4 and p[1, 0, 0] == 10


def _setup(seed=0):
    fp = random_float_params(seed)
    fq = FeatureQuant(offset=-2.0, shift=4)
    return fp, fq, quantize_params(fp, fq)


def test_integer_model_tracks_float_fake_quant_model():
    fp, fq, ip = _setup()
    fx = FeatureExtractor()
    rng = np.random.default_rng(3)
    agree, n, rel = 0, 30, []
    for _ in range(n):
        x = (rng.normal(0, rng.uniform(200, 6000), 16000)).astype(np.int16)
        feat = fx.features_int8(x, fq)
        li, _ = forward_int(ip, feat)
        lf = forward_float(fp, feat, fake_quant=True)
        agree += int(np.argmax(li) == np.argmax(lf))
        rel.append(np.abs(li * ip.logit_scale - lf).max() / (np.abs(lf).max() + 1e-9))
    assert agree >= n - 1
    assert np.median(rel) < 0.03


def test_bit_widths_fit_hardware():
    fp, fq, ip = _setup()
    feat = np.full((49, 32), 127, np.int8)  # worst-case input
    _, inter = forward_int(ip, feat, keep=True)
    for k, v in inter.items():
        if k.endswith("_acc"):
            assert np.abs(v.astype(np.int64)).max() < 2**24  # fits 25-bit DSP48 A port
    assert np.abs(inter["logits"].astype(np.int64)).max() < 2**31
    for L in ip.convs:
        assert L.M.max() < 2**15 and L.S.min() >= 1 and L.S.max() <= 47


def test_trigger_fsm_k_of_n_and_refractory():
    t = TriggerConfig(window=4, k_required=3, refractory=5)
    fsm = TriggerFSM(t, margin_int=10)
    kw = np.array([0, 0, 50])   # margin 50 -> hit
    no = np.array([0, 60, 50])  # margin -10 -> miss
    seq = [kw, no, kw, kw, kw, kw, kw, kw, kw, kw, kw]
    fires = [fsm.step(l) for l in seq]
    # hits at 0,2,3 -> fire on index 3; refractory 5 (idx 4..8); then hits 9,10 -> not yet 3
    assert fires == [False, False, False, True] + [False] * 5 + [False, False]
    assert keyword_margin(np.array([5, 7, 20])) == 13
