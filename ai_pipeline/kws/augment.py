"""Data augmentation (numpy). WHY each one:

- time shift:  the FPGA runs a sliding window, so the keyword can sit anywhere
               in the 1 s window, not neatly centred like dataset clips.
- noise mix:   the deployment is an ambulance. Mixing siren / road / crowd
               noise at random SNRs (down to -5 dB) during training is the
               single biggest factor for accuracy in noise. Put your own
               siren recordings in a folder and pass --noise-dir.
- gain:        speaker distance and mic placement vary; the log-mel front end
               turns gain into an offset the network must learn to ignore.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np


def fix_length(x: np.ndarray, n: int, rng: Optional[np.random.Generator] = None, max_shift: int = 0
               ) -> np.ndarray:
    """Pad/crop to n samples, with an optional random shift of up to +-max_shift."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros(n)
    shift = int(rng.integers(-max_shift, max_shift + 1)) if (rng is not None and max_shift) else 0
    if len(x) >= n:
        start = (len(x) - n) // 2 - shift
        start = int(np.clip(start, 0, len(x) - n))
        out[:] = x[start:start + n]
    else:
        start = (n - len(x)) // 2 + shift
        start = int(np.clip(start, 0, n - len(x)))
        out[start:start + len(x)] = x
    return out


def random_crop(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))))
    s = int(rng.integers(0, len(noise) - n + 1))
    return np.asarray(noise[s:s + n], dtype=np.float64)


def mix_noise(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    ps = float(np.mean(x ** 2)) + 1e-9
    pn = float(np.mean(noise ** 2)) + 1e-9
    return x + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))


def random_gain(x: np.ndarray, rng: np.random.Generator, db_range=(-6.0, 6.0)) -> np.ndarray:
    return x * 10 ** (rng.uniform(*db_range) / 20)


def silence_clip(noises: List[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    """'Silence' class = background noise only, at a random (often low) level."""
    if not noises or rng.random() < 0.1:
        return rng.normal(0, rng.uniform(0, 30), n)  # near-digital silence
    nz = random_crop(noises[int(rng.integers(len(noises)))], n, rng)
    rms = np.sqrt(np.mean(nz ** 2)) + 1e-9
    return nz * (rng.uniform(30, 3000) / rms)


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def augment(x: np.ndarray, n: int, noises: List[np.ndarray], rng: np.random.Generator,
            max_shift: int, noise_prob: float, snr_range) -> np.ndarray:
    y = fix_length(x, n, rng, max_shift)
    y = random_gain(y, rng)
    if noises and rng.random() < noise_prob and np.any(y):
        nz = random_crop(noises[int(rng.integers(len(noises)))], n, rng)
        y = mix_noise(y, nz, rng.uniform(*snr_range))
    return to_int16(y)
