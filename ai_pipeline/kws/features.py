"""Feature extraction — the SPECIFICATION the FPGA front end must implement.

    x (int16 PCM, 16 kHz)
      -> frames of 512 samples every 320 samples (49 frames per 1 s)
      -> multiply by Hann window (Q1.15 ROM: hann_q15)
      -> 512-pt FFT, power |X[k]|^2 for k = 0..256
      -> mel energies E[m] = sum_k fb[m,k] * |X[k]|^2  (fb = Q0.16 ROM, <= 2 non-zeros per k)
      -> L[m] = log2(E[m] + eps)                       (leading-one detect + LUT)
      -> q[m] = clamp(round((L[m] - offset) * 2^shift), -128, 127)   int8 feature

Training uses THIS code (the same quantized window/filterbank ROM values the
RTL uses), so the network learns from exactly what the hardware will
produce. The RTL front end is verified against `log_mel()` with a tolerance
(an FFT IP's internal rounding won't be bit-identical to numpy); the neural
net core is then verified BIT-EXACTLY against golden.py using int8 features.
That split keeps the hard bit-exact requirement on the part that's easy to
make bit-exact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FeatureConfig


def hann_q15(cfg: FeatureConfig) -> np.ndarray:
    """Periodic Hann window quantized to signed Q1.15 (int16 ROM)."""
    n = np.arange(cfg.fft_size)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * n / cfg.fft_size)
    return np.clip(np.round(w * (1 << cfg.window_bits)), 0, (1 << cfg.window_bits) - 1).astype(np.int32)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def melfb_q16(cfg: FeatureConfig) -> np.ndarray:
    """Triangular HTK-mel filterbank (n_mels x n_bins), unsigned Q0.16 ROM.

    Adjacent triangles overlap by half, so every FFT bin feeds at most two
    mel bands -> the RTL can stream bins and update 2 accumulators per bin.
    """
    mels = np.linspace(_hz_to_mel(cfg.fmin_hz), _hz_to_mel(cfg.fmax_hz), cfg.n_mels + 2)
    hz = _mel_to_hz(mels)
    bin_hz = np.arange(cfg.n_bins) * cfg.sample_rate / cfg.fft_size
    fb = np.zeros((cfg.n_mels, cfg.n_bins))
    for m in range(cfg.n_mels):
        lo, ce, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bin_hz - lo) / (ce - lo)
        down = (hi - bin_hz) / (hi - ce)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    q = np.round(fb * (1 << cfg.melfb_bits))
    return np.clip(q, 0, (1 << cfg.melfb_bits) - 1).astype(np.int64)


@dataclass
class FeatureQuant:
    """int8 = clamp(round((log2E - offset) * 2**shift)). Power-of-two scale so
    the RTL does a shift, not a multiply. Calibrated once from training data."""
    offset: float = -10.0
    shift: int = 3

    def quantize(self, L: np.ndarray) -> np.ndarray:
        q = np.floor((L - self.offset) * (1 << self.shift) + 0.5)
        return np.clip(q, -128, 127).astype(np.int8)

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        return q.astype(np.float64) / (1 << self.shift) + self.offset


class FeatureExtractor:
    def __init__(self, cfg: FeatureConfig = FeatureConfig()):
        self.cfg = cfg
        self.window = hann_q15(cfg).astype(np.float64) / (1 << cfg.window_bits)
        self.fb = melfb_q16(cfg).astype(np.float64) / (1 << cfg.melfb_bits)

    def frames(self, x: np.ndarray) -> np.ndarray:
        c = self.cfg
        n = 1 + (len(x) - c.fft_size) // c.hop
        idx = np.arange(c.fft_size)[None, :] + c.hop * np.arange(n)[:, None]
        return x[idx]

    def log_mel(self, x_int16: np.ndarray) -> np.ndarray:
        """(n_frames, n_mels) float log2 energies. x is int16 PCM (any length >= 512)."""
        x = np.asarray(x_int16, dtype=np.float64) / 32768.0
        fr = self.frames(x) * self.window
        spec = np.fft.rfft(fr, n=self.cfg.fft_size, axis=1)
        power = spec.real ** 2 + spec.imag ** 2
        mel = power @ self.fb.T
        return np.log2(mel + self.cfg.log_eps)

    def features_int8(self, x_int16: np.ndarray, fq: FeatureQuant) -> np.ndarray:
        return fq.quantize(self.log_mel(x_int16))


def calibrate_feature_quant(log_mels: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.9) -> FeatureQuant:
    """Pick offset/shift so the bulk of training features fill int8 without clipping.

    shift = largest power of two such that (hi - lo) * 2^shift <= 255.
    offset = centre of [lo, hi], rounded to the int8 step so it's exact in RTL.
    """
    lo, hi = np.percentile(log_mels, [lo_pct, hi_pct])
    span = max(hi - lo, 1e-3)
    shift = int(np.floor(np.log2(255.0 / span)))
    shift = max(0, min(shift, 7))
    centre = (lo + hi) / 2.0
    step = 1.0 / (1 << shift)
    offset = np.round(centre / step) * step
    return FeatureQuant(offset=float(offset), shift=shift)
