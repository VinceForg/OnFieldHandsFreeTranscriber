"""Single source of truth for every number the FPGA and the training must agree on.

If you change anything here, re-run training AND re-export: the RTL's ROM
contents and localparams are generated from these values (export.py writes
kws_params.vh), so hardware and model can never silently disagree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

LABELS = ("silence", "unknown", "keyword")
SILENCE, UNKNOWN, KEYWORD = 0, 1, 2


@dataclass(frozen=True)
class FeatureConfig:
    """Log-mel front end, chosen to be cheap in RTL.

    - 512-point FFT (power of two -> Xilinx FFT IP or a radix-2 core)
    - 32 ms window, 20 ms hop -> 49 frames per 1 s clip (same framing as
      'Hello Edge' KWS on microcontrollers)
    - 32 mel bands (power of two -> simple addressing)
    - log2 instead of ln/log10: in hardware, log2 = position of the leading
      one + a small LUT for the fraction
    - NO DCT (no MFCC): the CNN learns from log-mel directly; skipping the
      DCT saves a 32x32 matrix multiply per frame in hardware.
    """
    sample_rate: int = 16000
    clip_samples: int = 16000
    fft_size: int = 512
    hop: int = 320
    n_mels: int = 32
    fmin_hz: float = 20.0
    fmax_hz: float = 7600.0
    log_eps: float = 2.0 ** -30   # floor inside log2 (silence)
    window_bits: int = 15         # Hann ROM: Q1.15
    melfb_bits: int = 16          # mel weights ROM: unsigned Q0.16

    @property
    def n_frames(self) -> int:
        return 1 + (self.clip_samples - self.fft_size) // self.hop  # = 49

    @property
    def n_bins(self) -> int:
        return self.fft_size // 2 + 1  # = 257


@dataclass(frozen=True)
class ModelConfig:
    """Plain CNN: 4 x (conv3x3 + ReLU [+ maxpool2]) -> global sum-pool -> FC.

    WHY plain 3x3 convs (not depthwise-separable DS-CNN): ONE layer type means
    ONE compute engine in RTL (a 3x3 MAC array + requantizer) reused for all
    four layers. DS-CNN saves MACs, but MACs are cheap on an Artix-7 (240
    DSP48s); engineering time is not. ~1.2 M MACs / inference -> ~12 ms at
    100 MHz with ONE multiplier, < 1 ms with 16 in parallel.
    """
    channels: Tuple[int, ...] = (8, 16, 32, 32)
    pool_after: Tuple[bool, ...] = (True, True, True, False)
    num_classes: int = 3


@dataclass(frozen=True)
class QuantConfig:
    """Integer arithmetic contract (see golden.py for the exact semantics)."""
    act_bits: int = 8            # activations int8; post-ReLU range [0, 127]
    weight_bits: int = 8         # weights int8 symmetric [-127, 127]
    mult_bits: int = 15          # requant multiplier M in [2^14, 2^15)  (fits DSP48 B port)
    input_scale: float = 1.0 / 128.0  # model input = int8 feature / 128


@dataclass(frozen=True)
class TriggerConfig:
    """Streaming decision logic that drives the interrupt pin."""
    infer_every_hops: int = 5     # run the CNN every 5 hops = every 100 ms
    window: int = 4               # look at the last 4 inferences (400 ms)
    k_required: int = 3           # fire if >= 3 of them say "keyword" ...
    margin_real: float = 1.0      # ... with logit margin >= this (tune with evaluate --sweep)
    refractory: int = 15          # then ignore for 15 inferences (1.5 s): one word = one pulse
    pulse_ms: int = 10            # interrupt pulse width on GPIO44


@dataclass
class TrainConfig:
    keyword: str = "marvin"       # any Speech Commands word, or a custom folder
    data_dir: str = "data"
    extra_noise_dirs: Tuple[str, ...] = ()  # e.g. ("data/siren",) — ambulance recordings
    unknown_ratio: float = 2.0    # unknown clips per keyword clip in each epoch
    silence_ratio: float = 0.5
    snr_db_range: Tuple[float, float] = (-5.0, 20.0)
    noise_prob: float = 0.8
    max_shift_ms: int = 100
    batch_size: int = 128
    epochs_float: int = 30
    epochs_qat: int = 10
    lr: float = 1e-3
    lr_qat: float = 1e-4
    seed: int = 0
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
