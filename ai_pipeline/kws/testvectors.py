"""Generate RTL test vectors from the golden model.

    python -m kws.testvectors --export export/ --out tv/ --clips data/.../marvin/*.wav
    python -m kws.testvectors --export export_random/ --out tv/ --random 8

For each case <n>:
  tv/<n>/pcm.mem          int16 audio, 16000 samples          (front-end test input)
  tv/<n>/logmel_q8.mem    log2 mel * 256 as int32, [t][m]     (front-end check, tolerance)
  tv/<n>/feat.mem         int8 features [t][m]                (NN core input)
  tv/<n>/conv{i}_out.mem  int8 HWC  (and pool{i}_out.mem)     (per-layer bit-exact checks)
  tv/<n>/gap.mem          int32, logits.mem int32, class.txt
Plus tv/stream/: a multi-second stream with keyword events and the exact
sample indices where the interrupt must fire (system-level check).

HOW TO USE IN THE TESTBENCH: $readmemh feat.mem into the feature buffer,
run one inference, compare each layer's output RAM to conv{i}_out.mem /
pool{i}_out.mem word by word, then logits. The FIRST mismatching layer tells
you where the bug is. Start with --random vectors: you don't need a trained
model to build and verify the datapath.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

from .config import FeatureConfig, LABELS, TriggerConfig
from .export import load_export, write_mem
from .features import FeatureExtractor
from .golden import StreamingKWS, forward_int


def _load_wav(path: Path) -> np.ndarray:
    from .dataset import load_wav_int16

    return load_wav_int16(path)


def write_case(out: Path, x: np.ndarray, p, fx: FeatureExtractor, fcfg: FeatureConfig) -> int:
    out.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x[: fcfg.clip_samples], dtype=np.int16)
    if len(x) < fcfg.clip_samples:
        x = np.pad(x, (0, fcfg.clip_samples - len(x)))
    L = fx.log_mel(x)
    feat = p.feature_quant.quantize(L)
    logits, inter = forward_int(p, feat, keep=True)
    write_mem(out / "pcm.mem", x, 16)
    write_mem(out / "logmel_q8.mem", np.round(L * 256).astype(np.int64), 32)
    write_mem(out / "feat.mem", feat, 8)
    for k, v in inter.items():
        if k.endswith("_out"):
            write_mem(out / f"{k}.mem", v, 8)
        elif k.endswith("_acc"):
            write_mem(out / f"{k}.mem", v, 32)
    write_mem(out / "gap.mem", inter["gap"], 32)
    write_mem(out / "logits.mem", inter["logits"], 32)
    cls = int(np.argmax(logits))
    (out / "class.txt").write_text(f"{cls} {LABELS[cls]}\n")
    return cls


def synth_stream(clips: List[np.ndarray], rng, fcfg: FeatureConfig, gap_s=(1.0, 2.5), noise_rms=200.0):
    parts, events = [], []
    pos = 0
    for c in clips:
        g = np.zeros(int(rng.uniform(*gap_s) * fcfg.sample_rate))
        parts.append(g)
        pos += len(g)
        events.append(pos)
        parts.append(c.astype(np.float64))
        pos += len(c)
    parts.append(np.zeros(fcfg.sample_rate))
    x = np.concatenate(parts) + rng.normal(0, noise_rms, pos + fcfg.sample_rate)
    return np.clip(np.round(x), -32768, 32767).astype(np.int16), events


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--random", type=int, default=0, help="also N random-noise clips")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    fcfg = FeatureConfig()
    p = load_export(a.export)
    fx = FeatureExtractor(fcfg)
    rng = np.random.default_rng(a.seed)
    audio = [_load_wav(Path(c)) for c in a.clips]
    for _ in range(a.random):
        t = np.arange(fcfg.clip_samples) / fcfg.sample_rate
        f0 = rng.uniform(150, 800)
        tone = 4000 * np.sin(2 * np.pi * f0 * t) * (np.sin(2 * np.pi * rng.uniform(1, 4) * t) > 0)
        audio.append(np.clip(tone + rng.normal(0, rng.uniform(100, 3000), len(t)), -32768, 32767).astype(np.int16))
    if not audio:
        raise SystemExit("give --clips and/or --random N")

    for i, x in enumerate(audio):
        cls = write_case(a.out / f"{i:03d}", x, p, fx, fcfg)
        print(f"case {i:03d}: class {LABELS[cls]}")

    stream, events = synth_stream(audio[: min(len(audio), 6)], rng, fcfg)
    fires = StreamingKWS(p, fcfg, TriggerConfig()).run(stream)
    sd = a.out / "stream"
    sd.mkdir(parents=True, exist_ok=True)
    write_mem(sd / "pcm.mem", stream, 16)
    (sd / "expected_fires.txt").write_text("\n".join(map(str, fires)) + ("\n" if fires else ""))
    (sd / "events.txt").write_text("\n".join(map(str, events)) + "\n")
    print(f"stream: {len(stream)} samples, interrupt fires at samples {fires}")


if __name__ == "__main__":
    main()
