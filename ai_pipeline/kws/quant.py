"""Quantization math shared by export.py (numpy) and the QAT model (torch).

Contract (integer, per output channel c of a conv layer):
    acc[c]  = bias_int[c] + sum(w_int8 * x_int8)               int32
    y[c]    = clamp((acc[c] * M[c] + 2^(S[c]-1)) >> S[c], 0, 127)   (>> is arithmetic)
with
    s_w[c]      = max|w_c| / 127           per-output-channel weight scale
    bias_int[c] = round(b[c] / (s_in * s_w[c]))
    M[c]*2^-S[c] ~= s_in * s_w[c] / s_out  with M in [2^14, 2^15)

WHY these choices:
- zero-points are always 0 (symmetric weights, ReLU outputs >= 0) -> no
  zero-point correction terms in the MAC loop, the RTL is just multiply-add.
- per-channel weight scales cost nothing in hardware (one M/S pair per
  output channel, read from a tiny ROM) and recover most of the accuracy lost
  to per-tensor quantization.
- 15-bit M: acc fits in 25 bits, M in 18 -> one DSP48E1 (25x18) does the
  requant multiply.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

W_QMAX = 127
A_QMAX = 127


def weight_scales_per_channel(w: np.ndarray) -> np.ndarray:
    """w: (co, ...) float -> (co,) scales."""
    m = np.abs(w.reshape(w.shape[0], -1)).max(axis=1)
    return np.where(m > 0, m / W_QMAX, 1.0)


def quantize_weights(w: np.ndarray, scales: np.ndarray) -> np.ndarray:
    shape = (-1,) + (1,) * (w.ndim - 1)
    return np.clip(np.round(w / scales.reshape(shape)), -W_QMAX, W_QMAX).astype(np.int8)


def quantize_multiplier(real: float, bits: int = 15) -> Tuple[int, int]:
    """real ~= M * 2^-S, with M in [2^(bits-1), 2^bits). Returns (M, S)."""
    if real <= 0:
        raise ValueError("requant multiplier must be positive")
    exp = int(np.floor(np.log2(real)))       # real = f * 2^exp, f in [1,2)
    S = (bits - 1) - exp                      # so that M = real * 2^S in [2^(bits-1), 2^bits)
    M = int(np.round(real * (2.0 ** S)))
    if M == (1 << bits):                      # rounding overflow
        M >>= 1
        S -= 1
    if not (1 <= S <= 47):
        raise ValueError(f"shift {S} out of range for multiplier {real}")
    return M, S


def requantize(acc: np.ndarray, M: np.ndarray, S: np.ndarray, lo: int = 0, hi: int = A_QMAX) -> np.ndarray:
    """Exact integer requant. acc (..., C) int64; M, S (C,). Round half up."""
    acc = acc.astype(np.int64)
    prod = acc * M.astype(np.int64)
    rounded = (prod + (np.int64(1) << (S.astype(np.int64) - 1))) >> S.astype(np.int64)
    return np.clip(rounded, lo, hi).astype(np.int8)


def fake_quant_np(x: np.ndarray, scale: float, lo: int, hi: int) -> np.ndarray:
    return np.clip(np.round(x / scale), lo, hi) * scale
