"""Bit-exact integer reference model — the spec the RTL must match exactly.

Pure numpy, no torch. Given int8 features, `forward_int` produces exactly the
integers the FPGA must produce at every layer boundary. testvectors.py dumps
these to .mem files; your Verilog testbench compares against them.

Data layout of every activation tensor: HWC, i.e. index = (y * W + x) * C + c,
with y = time frame, x = mel band / pooled column, c = channel.

Per conv layer (3x3, stride 1, zero padding 1):
    acc[y,x,co] = b[co] + sum_{ci,ky,kx} w[co,ci,ky,kx] * in[y+ky-1, x+kx-1, ci]
    out[y,x,co] = clamp((acc * M[co] + 2^(S[co]-1)) >>> S[co], 0, 127)
    if pool: out = max over non-overlapping 2x2 blocks (odd edge dropped)
Head:
    gap[c]    = sum_{y,x} out4[y,x,c]                        (int32, no division)
    logit[k]  = fc_b[k] + sum_c fc_w[k,c] * gap[c]           (int32)
Trigger (every inference):
    hit       = (logit[KEYWORD] - max(logit[SILENCE], logit[UNKNOWN])) >= margin_int
    fire when >= K of the last W inferences were hits, then stay quiet for R inferences
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import KEYWORD, LABELS, FeatureConfig, ModelConfig, QuantConfig, TriggerConfig
from .features import FeatureExtractor, FeatureQuant
from .quant import (A_QMAX, quantize_multiplier, quantize_weights, requantize,
                    weight_scales_per_channel)


# ---------------------------------------------------------------------------
# Parameter containers
# ---------------------------------------------------------------------------
@dataclass
class FloatParams:
    """Weights after BN folding + the activation scales learned during QAT."""
    conv_w: List[np.ndarray]          # (co, ci, 3, 3)
    conv_b: List[np.ndarray]          # (co,)
    pool: List[bool]
    act_scales: List[float]           # output scale of each conv layer
    fc_w: np.ndarray                  # (k, c)
    fc_b: np.ndarray                  # (k,)
    input_scale: float = 1.0 / 128.0


@dataclass
class ConvLayerInt:
    w: np.ndarray   # int8 (co, ci, 3, 3)
    b: np.ndarray   # int32 (co,)
    M: np.ndarray   # int32 (co,)
    S: np.ndarray   # int32 (co,)
    pool: bool


@dataclass
class IntParams:
    convs: List[ConvLayerInt]
    fc_w: np.ndarray                  # int8 (k, c)
    fc_b: np.ndarray                  # int32 (k,)
    feature_quant: FeatureQuant
    margin_int: int
    logit_scale: float                # real logit per integer unit (documentation)
    act_scales: List[float] = field(default_factory=list)
    labels: Tuple[str, ...] = LABELS


def output_hw(fcfg: FeatureConfig, mcfg: ModelConfig) -> Tuple[int, int]:
    h, w = fcfg.n_frames, fcfg.n_mels
    for p in mcfg.pool_after:
        if p:
            h, w = h // 2, w // 2
    return h, w


def quantize_params(fp: FloatParams, fq: FeatureQuant, fcfg: FeatureConfig = FeatureConfig(),
                    mcfg: ModelConfig = ModelConfig(), qcfg: QuantConfig = QuantConfig(),
                    tcfg: TriggerConfig = TriggerConfig()) -> IntParams:
    s_in = fp.input_scale
    convs = []
    for w, b, pool, s_out in zip(fp.conv_w, fp.conv_b, fp.pool, fp.act_scales):
        s_w = weight_scales_per_channel(w)
        w_q = quantize_weights(w, s_w)
        b_q = np.round(b / (s_in * s_w)).astype(np.int64)
        if np.abs(b_q).max(initial=0) >= 2**31:
            raise ValueError("bias overflow int32")
        MS = [quantize_multiplier(s_in * s_w[c] / s_out, qcfg.mult_bits) for c in range(w.shape[0])]
        convs.append(ConvLayerInt(w_q, b_q.astype(np.int32), np.array([m for m, _ in MS], np.int32),
                                  np.array([s for _, s in MS], np.int32), bool(pool)))
        s_in = s_out
    h, w_ = output_hw(fcfg, mcfg)
    s_gap = s_in / (h * w_)                 # float model uses MEAN; integer uses SUM -> fold 1/(h*w)
    s_fc = max(float(np.abs(fp.fc_w).max()), 1e-12) / 127.0  # per-TENSOR so int logits compare directly
    fc_w = np.clip(np.round(fp.fc_w / s_fc), -127, 127).astype(np.int8)
    fc_b = np.round(fp.fc_b / (s_gap * s_fc)).astype(np.int32)
    logit_scale = s_gap * s_fc
    margin_int = max(1, int(np.ceil(tcfg.margin_real / logit_scale)))
    return IntParams(convs, fc_w, fc_b, fq, margin_int, logit_scale, list(fp.act_scales))


def random_float_params(seed: int = 0, mcfg: ModelConfig = ModelConfig()) -> FloatParams:
    """Plausible random weights: lets you build and verify RTL before training finishes."""
    rng = np.random.default_rng(seed)
    ws, bs, scales = [], [], []
    cin = 1
    for co in mcfg.channels:
        fan_in = cin * 9
        ws.append(rng.normal(0, np.sqrt(2.0 / fan_in), (co, cin, 3, 3)))
        bs.append(rng.normal(0, 0.05, co))
        scales.append(float(rng.uniform(0.02, 0.06)))
        cin = co
    fc_w = rng.normal(0, 0.3, (mcfg.num_classes, cin))
    fc_b = rng.normal(0, 0.1, mcfg.num_classes)
    return FloatParams(ws, bs, list(mcfg.pool_after), scales, fc_w, fc_b)


# ---------------------------------------------------------------------------
# Integer forward pass
# ---------------------------------------------------------------------------
def conv3x3_acc(x_hwc: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """int64 accumulators (H, W, Co). x int8 (H, W, Ci); w (Co, Ci, 3, 3)."""
    H, W, Ci = x_hwc.shape
    xp = np.zeros((H + 2, W + 2, Ci), np.int64)
    xp[1:-1, 1:-1] = x_hwc
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(0, 1))  # (H, W, Ci, 3, 3)
    patches = win.reshape(H * W, Ci * 9)                                    # order ci, ky, kx
    wm = w.astype(np.int64).reshape(w.shape[0], Ci * 9)                     # same order
    acc = patches @ wm.T + b.astype(np.int64)
    return acc.reshape(H, W, w.shape[0])


def maxpool2(x: np.ndarray) -> np.ndarray:
    H, W, C = x.shape
    h, w = H // 2, W // 2
    return x[: 2 * h, : 2 * w].reshape(h, 2, w, 2, C).max(axis=(1, 3))


def forward_int(p: IntParams, feat: np.ndarray, keep: bool = False
                ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """feat: int8 (n_frames, n_mels). Returns int64 logits and (optionally) every intermediate."""
    x = feat.astype(np.int8)[:, :, None]
    inter: Dict[str, np.ndarray] = {"input": x.copy()} if keep else {}
    for i, L in enumerate(p.convs, 1):
        acc = conv3x3_acc(x, L.w, L.b)
        if keep:
            inter[f"conv{i}_acc"] = acc.astype(np.int32)
        x = requantize(acc, L.M, L.S, 0, A_QMAX)
        if keep:
            inter[f"conv{i}_out"] = x.copy()
        if L.pool:
            x = maxpool2(x)
            if keep:
                inter[f"pool{i}_out"] = x.copy()
    gap = x.astype(np.int64).sum(axis=(0, 1))
    logits = p.fc_b.astype(np.int64) + p.fc_w.astype(np.int64) @ gap
    if keep:
        inter["gap"] = gap.astype(np.int32)
        inter["logits"] = logits.astype(np.int32)
    return logits, inter


def keyword_margin(logits: np.ndarray) -> int:
    others = [logits[i] for i in range(len(logits)) if i != KEYWORD]
    return int(logits[KEYWORD] - max(others))


# ---------------------------------------------------------------------------
# Float mirror (what the QAT model computes) — used to validate the integer path
# ---------------------------------------------------------------------------
def forward_float(fp: FloatParams, feat_int8: np.ndarray, fake_quant: bool = True) -> np.ndarray:
    x = feat_int8.astype(np.float64)[:, :, None] * fp.input_scale
    for w, b, pool, s in zip(fp.conv_w, fp.conv_b, fp.pool, fp.act_scales):
        if fake_quant:
            sw = weight_scales_per_channel(w)
            w = quantize_weights(w, sw).astype(np.float64) * sw[:, None, None, None]
        H, W, Ci = x.shape
        xp = np.zeros((H + 2, W + 2, Ci))
        xp[1:-1, 1:-1] = x
        win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(0, 1)).reshape(H * W, Ci * 9)
        y = (win @ w.reshape(w.shape[0], -1).T + b).reshape(H, W, -1)
        y = np.maximum(y, 0)
        if fake_quant:
            y = np.clip(np.round(y / s), 0, A_QMAX) * s
        x = maxpool2(y) if pool else y
    gap = x.mean(axis=(0, 1))
    return fp.fc_w @ gap + fp.fc_b


# ---------------------------------------------------------------------------
# Streaming decision logic (drives the interrupt pin)
# ---------------------------------------------------------------------------
class TriggerFSM:
    def __init__(self, tcfg: TriggerConfig, margin_int: int):
        self.t = tcfg
        self.margin = margin_int
        self.hist: deque = deque(maxlen=tcfg.window)
        self.refractory = 0

    def reset(self) -> None:
        self.hist.clear()
        self.refractory = 0

    def step(self, logits: np.ndarray) -> bool:
        return self.step_margin(keyword_margin(logits))

    def step_margin(self, margin: int) -> bool:
        """Same as step(), given the keyword margin directly (lets a margin sweep
        reuse one network pass)."""
        hit = margin >= self.margin
        if self.refractory > 0:
            self.refractory -= 1
            self.hist.append(False)  # hits during refractory don't count toward the next fire
            return False
        self.hist.append(hit)
        if sum(self.hist) >= self.t.k_required:
            self.refractory = self.t.refractory
            self.hist.clear()
            return True
        return False


class StreamingKWS:
    """What the FPGA does continuously: features every hop, CNN every N hops, FSM."""

    def __init__(self, p: IntParams, fcfg: FeatureConfig = FeatureConfig(),
                 tcfg: TriggerConfig = TriggerConfig(), margin_int: Optional[int] = None):
        self.p, self.f, self.t = p, fcfg, tcfg
        self.fx = FeatureExtractor(fcfg)
        self.fsm = TriggerFSM(tcfg, p.margin_int if margin_int is None else margin_int)

    def run(self, x: np.ndarray, return_margins: bool = False):
        """x: int16 stream. Returns sample indices where the interrupt fires."""
        self.fsm.reset()
        feats = self.fx.features_int8(x, self.p.feature_quant)  # (n_frames_total, n_mels)
        n = self.f.n_frames
        fires: List[int] = []
        margins: List[Tuple[int, int]] = []
        for i in range(n - 1, feats.shape[0], self.t.infer_every_hops):
            logits, _ = forward_int(self.p, feats[i - n + 1: i + 1])
            end_sample = i * self.f.hop + self.f.fft_size
            if return_margins:
                margins.append((end_sample, keyword_margin(logits)))
            if self.fsm.step(logits):
                fires.append(end_sample)
        return (fires, margins) if return_margins else fires


def fires_from_margins(margins: Sequence[Tuple[int, int]], tcfg: TriggerConfig, margin_int: int) -> List[int]:
    """Replay the trigger FSM over precomputed (end_sample, keyword_margin) pairs.
    Gives exactly the same fires as StreamingKWS.run() with that margin_int."""
    fsm = TriggerFSM(tcfg, margin_int)
    return [t for t, m in margins if fsm.step_margin(m)]


def classify_clip(p: IntParams, x_int16: np.ndarray, fcfg: FeatureConfig = FeatureConfig()) -> int:
    fx = FeatureExtractor(fcfg)
    feat = fx.features_int8(x_int16[: fcfg.clip_samples], p.feature_quant)
    logits, _ = forward_int(p, feat)
    return int(np.argmax(logits))


def label_name(i: int) -> str:
    return LABELS[i]


def describe(p: IntParams, fcfg: FeatureConfig = FeatureConfig()) -> str:
    lines = []
    h, w, c = fcfg.n_frames, fcfg.n_mels, 1
    macs = 0
    for i, L in enumerate(p.convs, 1):
        co = L.w.shape[0]
        macs += h * w * 9 * c * co
        lines.append(f"conv{i}: {h}x{w}x{c} -> {h}x{w}x{co}  params {L.w.size + co}  "
                     f"M range [{L.M.min()}, {L.M.max()}] S range [{L.S.min()}, {L.S.max()}]")
        if L.pool:
            h, w = h // 2, w // 2
            lines.append(f"  pool -> {h}x{w}x{co}")
        c = co
    macs += p.fc_w.size
    n_w = sum(L.w.size for L in p.convs) + p.fc_w.size
    n_b = sum(L.b.size for L in p.convs) + p.fc_b.size
    lines.append(f"gap(sum {h}x{w}) -> {c};  fc {c} -> {p.fc_w.shape[0]}")
    lines.append(f"weights {n_w} x int8 = {n_w} B, biases {n_b} x int32 = {4 * n_b} B, "
                 f"MACs/inference {macs:,}")
    lines.append(f"margin_int {p.margin_int} (= {p.margin_int * p.logit_scale:.3f} real logit units)")
    return "\n".join(lines)
