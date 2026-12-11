"""Evaluate the EXPORTED integer model — i.e. exactly what the FPGA will compute.

    python -m kws.evaluate --export runs/marvin/export --data-dir data --keyword marvin \
        --noise-dir data/siren --snr clean 10 5 0 --stream-minutes 20 --sweep

Reports:
 1. Clip-level (test split, never seen in training): accuracy, keyword recall,
    false-accept rate — at each SNR with your siren noise mixed in.
 2. Streaming: long synthetic recordings (keyword + other words + noise) run
    through StreamingKWS (sliding window + trigger FSM). Reports the two
    numbers that matter for the PoC:
       detection rate = keyword events that produced an interrupt
       false alarms per hour
    --sweep tries several trigger margins so you can choose the operating
    point (>= 95 % detection with the fewest false alarms) and re-export with
    `python -m kws.export --checkpoint ... --margin <chosen>`.

Streaming results here are an UPPER bound on the real system: real speech
through the Nexys PDM mic in a real ambulance will be worse. That gap is
exactly what the on-hardware hw_kws_trials test measures.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .augment import fix_length, mix_noise, random_crop, silence_clip, to_int16
from .config import KEYWORD, LABELS, FeatureConfig, TriggerConfig
from .dataset import SC_DIR, build_splits, load_noise_dirs, load_wav_int16
from .export import load_export
from .features import FeatureExtractor
from .golden import IntParams, StreamingKWS, fires_from_margins, forward_int


def clip_eval(p: IntParams, clips: Sequence[Tuple[np.ndarray, int]], noises: List[np.ndarray],
              snr: Optional[float], rng: np.random.Generator, fcfg: FeatureConfig = FeatureConfig()) -> np.ndarray:
    fx = FeatureExtractor(fcfg)
    conf = np.zeros((3, 3), dtype=np.int64)
    for x, label in clips:
        y = fix_length(x, fcfg.clip_samples)
        if snr is not None and noises and np.any(y):
            y = mix_noise(y, random_crop(noises[int(rng.integers(len(noises)))], len(y), rng), snr)
        logits, _ = forward_int(p, fx.features_int8(to_int16(y), p.feature_quant))
        conf[label, int(np.argmax(logits))] += 1
    return conf


def conf_summary(conf: np.ndarray) -> str:
    acc = np.trace(conf) / max(conf.sum(), 1)
    rec = conf[KEYWORD, KEYWORD] / max(conf[KEYWORD].sum(), 1)
    fa = conf[[0, 1], KEYWORD].sum() / max(conf[[0, 1]].sum(), 1)
    return f"acc {acc:6.2%}  keyword recall {rec:6.2%}  false-accept {fa:6.2%}"


def make_stream(kw: List[np.ndarray], unk: List[np.ndarray], noises: List[np.ndarray], minutes: float,
                snr: Optional[float], rng: np.random.Generator, fs: int = 16000, kw_every_s=(6.0, 12.0)
                ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Keyword roughly every 6-12 s, other words in between, noise underneath."""
    n_total = int(minutes * 60 * fs)
    x = np.zeros(n_total)
    events = []
    t = int(rng.uniform(1, 3) * fs)
    while t < n_total - 2 * fs:
        next_kw = t + int(rng.uniform(*kw_every_s) * fs)
        while t < next_kw - 2 * fs and unk:  # fill with distractor words
            c = unk[int(rng.integers(len(unk)))].astype(np.float64)
            if t + len(c) >= n_total:
                break
            x[t:t + len(c)] += c
            t += len(c) + int(rng.uniform(0.2, 1.5) * fs)
        t = max(t, next_kw)
        if t + fs >= n_total:
            break
        c = kw[int(rng.integers(len(kw)))].astype(np.float64)
        x[t:t + len(c)] += c
        events.append((t, t + len(c)))
        t += len(c) + int(rng.uniform(0.5, 1.5) * fs)
    if snr is not None and noises:
        x = mix_noise(x, random_crop(noises[int(rng.integers(len(noises)))], n_total, rng), snr)
    return to_int16(x), events


def score_stream(fires: List[int], events: List[Tuple[int, int]], fs: int = 16000, late_s: float = 1.5
                 ) -> Tuple[int, int, int]:
    """A fire counts as a hit if it lands inside [event_start, event_end + late_s]."""
    used = set()
    hits = 0
    for s, e in events:
        for j, f in enumerate(fires):
            if j not in used and s <= f <= e + late_s * fs:
                used.add(j)
                hits += 1
                break
    return hits, len(events) - hits, len(fires) - len(used)


def stream_eval(p: IntParams, kw, unk, noises, minutes, snr, rng, margins_real: Optional[List[float]] = None):
    """Run the integer network ONCE over the stream, then replay only the cheap
    trigger logic for each margin (identical result to re-running per margin)."""
    x, events = make_stream(kw, unk, noises, minutes, snr, rng)
    tcfg = TriggerConfig()
    _, margins = StreamingKWS(p, FeatureConfig(), tcfg).run(x, return_margins=True)
    rows = []
    for m in margins_real or [None]:
        margin_int = p.margin_int if m is None else max(1, int(np.ceil(m / p.logit_scale)))
        fires = fires_from_margins(margins, tcfg, margin_int)
        hits, misses, fas = score_stream(fires, events)
        rows.append((m, hits, len(events), fas, fas / (minutes / 60)))
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--keyword", default="marvin")
    ap.add_argument("--custom-dir", type=Path)
    ap.add_argument("--noise-dir", action="append", default=[])
    ap.add_argument("--snr", nargs="+", default=["clean", "10", "5", "0"])
    ap.add_argument("--max-clips", type=int, default=3000)
    ap.add_argument("--stream-minutes", type=float, default=10.0)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args(argv)

    p = load_export(a.export)
    rng = np.random.default_rng(0)
    sc = Path(a.data_dir) / SC_DIR
    sp = build_splits(sc, a.keyword, a.custom_dir)
    noise_dirs = [Path(d) for d in a.noise_dir] or [sc / "_background_noise_"]
    noises = load_noise_dirs(noise_dirs)

    kw = [load_wav_int16(f) for f in sp.keyword["test"]]
    unk_files = [sp.unknown["test"][i] for i in rng.choice(len(sp.unknown["test"]),
                                                            min(a.max_clips, len(sp.unknown["test"])), replace=False)]
    unk = [load_wav_int16(f) for f in unk_files]
    sil = [to_int16(silence_clip(noises, 16000, rng)) for _ in range(len(kw) // 2)]
    clips = [(x, KEYWORD) for x in kw] + [(x, 1) for x in unk] + [(x, 0) for x in sil]
    print(f"test clips: {len(kw)} keyword, {len(unk)} unknown, {len(sil)} silence; noise from {noise_dirs}")

    print("\n== clip level (integer model) ==")
    for s in a.snr:
        snr = None if s == "clean" else float(s)
        conf = clip_eval(p, clips, noises, snr, rng)
        print(f"  SNR {s:>5}: {conf_summary(conf)}")

    print(f"\n== streaming, {a.stream_minutes:g} min per condition ==")
    margins = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0] if a.sweep else None
    pooled = {}
    for s in a.snr:
        snr = None if s == "clean" else float(s)
        print(f"  [running SNR {s} ...]", flush=True)
        for m, hits, n, fas, fah in stream_eval(p, kw, unk, noises, a.stream_minutes, snr, rng, margins):
            tag = "export" if m is None else f"margin {m:4.2f}"
            ok = "PASS" if hits / max(n, 1) >= 0.95 else "FAIL"
            print(f"  SNR {s:>5} {tag:>12}: detected {hits}/{n} = {hits / max(n, 1):6.2%} [{ok}]  "
                  f"false alarms {fas} ({fah:.1f}/hour)")
            agg = pooled.setdefault(tag, [0, 0, 0])
            agg[0] += hits; agg[1] += n; agg[2] += fas
    total_h = a.stream_minutes * len(a.snr) / 60
    print(f"\n== pooled over all SNRs ({a.stream_minutes * len(a.snr):g} min of audio) ==")
    for tag, (hits, n, fas) in pooled.items():
        r = hits / max(n, 1)
        # 95 % confidence half-width for a proportion (normal approximation)
        hw = 1.96 * np.sqrt(max(r * (1 - r), 1e-9) / max(n, 1))
        print(f"  {tag:>12}: detected {hits}/{n} = {r:6.2%} (+-{hw:.1%})  "
              f"[{'PASS' if r >= 0.95 else 'FAIL'}]  false alarms {fas} ({fas / total_h:.1f}/hour)")
    print(f"  export uses margin_int {p.margin_int} = {p.margin_int * p.logit_scale:.2f} (set MARGIN + STEP='export' to change)")


if __name__ == "__main__":
    main()
