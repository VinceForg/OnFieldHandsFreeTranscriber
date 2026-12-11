import wave
from pathlib import Path

import numpy as np

from kws.augment import augment, fix_length, mix_noise
from kws.config import KEYWORD, SILENCE, UNKNOWN
from kws.dataset import build_splits, epoch_items, load_wav_int16


def _wav(p: Path, n=16000, rate=16000, val=1000):
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes((np.full(n, val, "<i2")).tobytes())


def _fake_sc(root: Path):
    for word, n in [("marvin", 10), ("go", 30), ("stop", 30)]:
        for i in range(n):
            _wav(root / word / f"spk{i}_nohash_0.wav")
    _wav(root / "_background_noise_" / "white.wav", n=48000)
    (root / "validation_list.txt").write_text("marvin/spk0_nohash_0.wav\ngo/spk0_nohash_0.wav\n")
    (root / "testing_list.txt").write_text("marvin/spk1_nohash_0.wav\ngo/spk1_nohash_0.wav\n")


def test_splits_and_balanced_epochs(tmp_path):
    _fake_sc(tmp_path)
    sp = build_splits(tmp_path, "marvin")
    assert len(sp.keyword["train"]) == 8 and len(sp.keyword["val"]) == 1 and len(sp.keyword["test"]) == 1
    assert len(sp.unknown["train"]) == 58
    items = epoch_items(sp, "train", 2.0, 0.5, np.random.default_rng(0))
    labels = [l for _, l in items]
    assert labels.count(KEYWORD) == 8 and labels.count(UNKNOWN) == 16 and labels.count(SILENCE) == 4
    assert all(p is None for p, l in items if l == SILENCE)


def test_load_wav_resamples(tmp_path):
    _wav(tmp_path / "a.wav", n=8000, rate=8000)
    assert len(load_wav_int16(tmp_path / "a.wav")) == 16000


def test_fix_length_and_shift():
    x = np.arange(1, 101, dtype=float)
    y = fix_length(x, 200)
    assert y[50] == 1 and y[149] == 100
    rng = np.random.default_rng(0)
    assert len(fix_length(np.ones(300), 200, rng, 20)) == 200


def test_mix_noise_snr():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 1000, 16000)
    n = rng.normal(0, 1, 16000)
    m = mix_noise(s, n, 5.0)
    snr = 10 * np.log10(np.mean(s ** 2) / np.mean((m - s) ** 2))
    assert abs(snr - 5.0) < 0.01


def test_augment_output_type():
    rng = np.random.default_rng(0)
    y = augment(np.ones(12000) * 500, 16000, [rng.normal(0, 100, 50000)], rng, 1600, 1.0, (0, 10))
    assert y.dtype == np.int16 and len(y) == 16000
