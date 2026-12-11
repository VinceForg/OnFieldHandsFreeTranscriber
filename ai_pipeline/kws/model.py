"""PyTorch model: float training with BatchNorm, then BN folding, then QAT.

Stages and WHY:
1. Float + BN: BatchNorm makes a small CNN train fast and reliably.
2. Fold BN into the conv weights/bias: at inference BN is just a per-channel
   scale and shift, which merges exactly into the preceding conv. Hardware
   never sees BN.
3. Quantization-aware training (QAT): fine-tune with int8 rounding SIMULATED
   in the forward pass (straight-through estimator for the gradient). The
   network learns weights that still work after rounding. Typically recovers
   most of the 1-5 % accuracy that naive post-training int8 loses on tiny nets.

The fake-quant here mirrors golden.py exactly: per-output-channel symmetric
int8 weights, ReLU outputs quantized to [0, 127] with one scale per layer,
zero-points always 0.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


def fq_weight(w: torch.Tensor) -> torch.Tensor:
    s = w.detach().abs().amax(dim=tuple(range(1, w.dim())), keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(w / s), -127, 127) * s
    return w + (q - w).detach()  # straight-through estimator


def fq_act(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round(x / scale), 0, 127) * scale
    return x + (q - x).detach()


class TinyKWS(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig(), use_bn: bool = True):
        super().__init__()
        self.cfg = cfg
        chans = [1] + list(cfg.channels)
        self.convs = nn.ModuleList(nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=True)
                                   for i in range(len(cfg.channels)))
        self.bns = nn.ModuleList(nn.BatchNorm2d(c) for c in cfg.channels) if use_bn else None
        self.fc = nn.Linear(chans[-1], cfg.num_classes)
        self.qat = False
        self.observe = True
        self.ema = 0.9
        self.register_buffer("act_scales", torch.ones(len(cfg.channels)))
        self.register_buffer("act_seen", torch.zeros(len(cfg.channels)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, 1, 49, 32) = int8 features / 128."""
        for i, conv in enumerate(self.convs):
            w = fq_weight(conv.weight) if self.qat else conv.weight
            x = F.conv2d(x, w, conv.bias, padding=1)
            if self.bns is not None:
                x = self.bns[i](x)
            x = F.relu(x)
            if self.qat:
                if (self.observe and self.training) or self.act_seen[i] == 0:
                    with torch.no_grad():
                        s = x.detach().amax().clamp_min(1e-6) / 127.0
                        if self.act_seen[i] == 0:
                            self.act_scales[i] = s
                        else:
                            self.act_scales[i] = self.ema * self.act_scales[i] + (1 - self.ema) * s
                        self.act_seen[i] = 1
                x = fq_act(x, self.act_scales[i])
            if self.cfg.pool_after[i]:
                x = F.max_pool2d(x, 2)
        x = x.mean(dim=(2, 3))
        return self.fc(x)

    def act_scale_list(self) -> List[float]:
        return [float(s) for s in self.act_scales]


@torch.no_grad()
def fold_bn(model: TinyKWS) -> TinyKWS:
    """Return a BN-free copy whose conv weights/biases include the BN transform."""
    assert model.bns is not None
    out = TinyKWS(model.cfg, use_bn=False)
    for conv, bn, dst in zip(model.convs, model.bns, out.convs):
        g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        dst.weight.copy_(conv.weight * g[:, None, None, None])
        dst.bias.copy_((conv.bias - bn.running_mean) * g + bn.bias)
    out.fc.load_state_dict(model.fc.state_dict())
    return out
