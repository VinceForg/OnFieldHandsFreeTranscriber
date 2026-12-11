"""Train the FPGA keyword spotter end to end.

    python -m kws.train --data-dir data --keyword marvin --noise-dir data/siren --out runs/marvin

Stages (each saved, so you can stop and resume / inspect):
  1. feature calibration   -> runs/<name>/feature_quant.json
  2. float training (BN)   -> runs/<name>/float.pt     (best val accuracy)
  3. BN fold + QAT          -> runs/<name>/qat.pt
  4. integer export         -> runs/<name>/export/      (.mem/.coe/.vh for the FPGA)
  5. integer check: the GOLDEN integer model is run on the validation set and
     its accuracy is printed next to the QAT model's. They should agree within
     ~0.5 %. If they don't, something in quantization is wrong — stop and fix
     it before writing any RTL against these weights.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .augment import augment, fix_length, silence_clip, to_int16
from .config import KEYWORD, LABELS, TrainConfig
from .dataset import SC_DIR, build_splits, download_speech_commands, epoch_items, load_noise_dirs, load_wav_int16
from .export import export
from .features import FeatureExtractor, FeatureQuant, calibrate_feature_quant
from .golden import FloatParams, forward_int, quantize_params
from .model import TinyKWS, fold_bn


class KWSDataset(Dataset):
    def __init__(self, items, cfg: TrainConfig, noises, fq: FeatureQuant, train: bool, seed: int):
        self.items, self.cfg, self.noises, self.fq, self.train, self.seed = items, cfg, noises, fq, train, seed
        self.fx = FeatureExtractor(cfg.features)

    def __len__(self):
        return len(self.items)

    def audio(self, i: int, rng: np.random.Generator) -> np.ndarray:
        path, label = self.items[i]
        n = self.cfg.features.clip_samples
        if path is None:
            return to_int16(silence_clip(self.noises, n, rng))
        x = load_wav_int16(path)
        if self.train:
            shift = self.cfg.max_shift_ms * self.cfg.features.sample_rate // 1000
            return augment(x, n, self.noises, rng, shift, self.cfg.noise_prob, self.cfg.snr_db_range)
        return to_int16(fix_length(x, n))

    def __getitem__(self, i: int):
        # Deterministic for val/test, fresh randomness every epoch for train.
        rng = np.random.default_rng((self.seed, i, int(time.time_ns() % 2**31) if self.train else 0))
        feat = self.fx.features_int8(self.audio(i, rng), self.fq)
        x = torch.from_numpy(feat.astype(np.float32) / 128.0)[None]  # (1, 49, 32)
        return x, self.items[i][1]


def calibrate(cfg: TrainConfig, splits, noises, n: int = 3000) -> FeatureQuant:
    rng = np.random.default_rng(cfg.seed)
    items = epoch_items(splits, "train", cfg.unknown_ratio, cfg.silence_ratio, rng)[:n]
    ds = KWSDataset(items, cfg, noises, FeatureQuant(), True, cfg.seed)
    L = np.concatenate([ds.fx.log_mel(ds.audio(i, rng)).ravel() for i in range(len(items))])
    return calibrate_feature_quant(L)


def run_epoch(model, loader, opt=None, device="cpu") -> Tuple[float, float, np.ndarray]:
    train = opt is not None
    model.train(train)
    crit = nn.CrossEntropyLoss()
    tot, correct, loss_sum = 0, 0, 0.0
    conf = np.zeros((3, 3), dtype=np.int64)
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = crit(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            tot += len(y)
            loss_sum += loss.item() * len(y)
            for t, p in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf[t, p] += 1
    return loss_sum / tot, correct / tot, conf


def kw_metrics(conf: np.ndarray) -> str:
    recall = conf[KEYWORD, KEYWORD] / max(conf[KEYWORD].sum(), 1)
    non_kw = conf[[0, 1]].sum()
    fa = conf[[0, 1], KEYWORD].sum() / max(non_kw, 1)
    return f"keyword recall {recall:.2%}  false-accept {fa:.2%}"


def integer_accuracy(fp: FloatParams, fq: FeatureQuant, cfg: TrainConfig, ds: KWSDataset) -> Tuple[float, np.ndarray]:
    ip = quantize_params(fp, fq, cfg.features, cfg.model, cfg.quant, cfg.trigger)
    conf = np.zeros((3, 3), dtype=np.int64)
    for i in range(len(ds)):
        rng = np.random.default_rng((ds.seed, i, 0))  # same audio as KWSDataset.__getitem__ (val mode)
        feat = ds.fx.features_int8(ds.audio(i, rng), fq)
        logits, _ = forward_int(ip, feat)
        conf[ds.items[i][1], int(np.argmax(logits))] += 1
    return np.trace(conf) / conf.sum(), conf


def float_params(model: TinyKWS, cfg: TrainConfig) -> FloatParams:
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    n = len(cfg.model.channels)
    return FloatParams([sd[f"convs.{i}.weight"] for i in range(n)], [sd[f"convs.{i}.bias"] for i in range(n)],
                       list(cfg.model.pool_after), model.act_scale_list(), sd["fc.weight"], sd["fc.bias"],
                       cfg.quant.input_scale)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--keyword", default="marvin")
    ap.add_argument("--custom-dir", type=Path, help="folder of your own keyword recordings")
    ap.add_argument("--noise-dir", action="append", default=[], help="extra noise (siren) folder; repeatable")
    ap.add_argument("--out", type=Path, default=Path("runs/default"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--qat-epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-float", action="store_true", help="reuse out/float.pt")
    a = ap.parse_args(argv)

    cfg = TrainConfig(keyword=a.keyword, data_dir=a.data_dir, extra_noise_dirs=tuple(a.noise_dir))
    if a.epochs is not None:
        cfg = replace(cfg, epochs_float=a.epochs)
    if a.qat_epochs is not None:
        cfg = replace(cfg, epochs_qat=a.qat_epochs)
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    sc = download_speech_commands(Path(cfg.data_dir))
    splits = build_splits(sc, cfg.keyword, a.custom_dir)
    print(splits.summary())
    noises = load_noise_dirs([sc / "_background_noise_", *map(Path, cfg.extra_noise_dirs)])
    print(f"{len(noises)} noise files")

    # 1. feature calibration
    fq_path = a.out / "feature_quant.json"
    if fq_path.exists():
        fq = FeatureQuant(**json.loads(fq_path.read_text()))
    else:
        fq = calibrate(cfg, splits, noises)
        fq_path.write_text(json.dumps(asdict(fq)))
    print(f"feature quant: offset {fq.offset} shift {fq.shift}")

    val_items = epoch_items(splits, "val", cfg.unknown_ratio, cfg.silence_ratio, np.random.default_rng(1))
    val_ds = KWSDataset(val_items, cfg, noises, fq, False, 1)
    val_dl = DataLoader(val_ds, cfg.batch_size, num_workers=a.workers)

    def train_loader(epoch: int) -> DataLoader:
        items = epoch_items(splits, "train", cfg.unknown_ratio, cfg.silence_ratio,
                            np.random.default_rng((cfg.seed, epoch)))
        return DataLoader(KWSDataset(items, cfg, noises, fq, True, epoch), cfg.batch_size, shuffle=True,
                          num_workers=a.workers, drop_last=True)

    # 2. float training
    model = TinyKWS(cfg.model).to(device)
    if a.skip_float and (a.out / "float.pt").exists():
        model.load_state_dict(torch.load(a.out / "float.pt", map_location=device))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs_float)
        best = -1.0
        for ep in range(cfg.epochs_float):
            tl, ta, _ = run_epoch(model, train_loader(ep), opt, device)
            vl, va, conf = run_epoch(model, val_dl, None, device)
            sched.step()
            print(f"[float {ep + 1}/{cfg.epochs_float}] train {ta:.2%}  val {va:.2%}  {kw_metrics(conf)}")
            if va > best:
                best = va
                torch.save(model.state_dict(), a.out / "float.pt")
        model.load_state_dict(torch.load(a.out / "float.pt", map_location=device))

    # 3. BN fold + QAT
    qmodel = fold_bn(model.cpu()).to(device)
    _, va_fold, _ = run_epoch(qmodel, val_dl, None, device)
    print(f"after BN fold (float): val {va_fold:.2%}  (must equal float val accuracy)")
    qmodel.qat = True
    with torch.no_grad():  # initialise activation scales from a few batches
        qmodel.train()
        for j, (x, _) in enumerate(train_loader(999)):
            qmodel(x.to(device))
            if j >= 10:
                break
    opt = torch.optim.Adam(qmodel.parameters(), lr=cfg.lr_qat)
    best, best_metrics = -1.0, {}
    for ep in range(cfg.epochs_qat):
        qmodel.observe = ep < max(1, cfg.epochs_qat // 3)  # freeze scales for the last 2/3
        tl, ta, _ = run_epoch(qmodel, train_loader(1000 + ep), opt, device)
        vl, va, conf = run_epoch(qmodel, val_dl, None, device)
        print(f"[qat {ep + 1}/{cfg.epochs_qat}] train {ta:.2%}  val {va:.2%}  {kw_metrics(conf)}  "
              f"scales {[round(s, 4) for s in qmodel.act_scale_list()]}")
        if va > best:
            best = va
            best_metrics = {"val_acc": va, "confusion": conf.tolist()}
            torch.save({
                "state_dict": {k: v.cpu() for k, v in qmodel.state_dict().items()},
                "act_scales": qmodel.act_scale_list(),
                "feature_quant": asdict(fq),
                "model_cfg": {"channels": list(cfg.model.channels), "pool_after": list(cfg.model.pool_after)},
                "keyword": cfg.keyword,
                "val_metrics": best_metrics,
            }, a.out / "qat.pt")

    # 4. export + 5. integer check
    ck = torch.load(a.out / "qat.pt", map_location="cpu", weights_only=False)
    qmodel.load_state_dict(ck["state_dict"])
    qmodel.cpu()
    fp = float_params(qmodel, cfg)
    ip = quantize_params(fp, fq, cfg.features, cfg.model, cfg.quant, cfg.trigger)
    export(ip, a.out / "export", cfg.features, cfg.model, cfg.trigger,
           {"keyword": cfg.keyword, "val_metrics": best_metrics})
    int_acc, int_conf = integer_accuracy(fp, fq, cfg, val_ds)
    print(f"\nQAT val {best:.2%}  vs  INTEGER golden val {int_acc:.2%}  ({kw_metrics(int_conf)})")
    print("confusion (rows=true, cols=pred, order " + ", ".join(LABELS) + "):\n" + str(int_conf))
    if abs(int_acc - best) > 0.01:
        print("WARNING: integer and QAT accuracy differ by >1% — check quantization before building RTL")
    print(f"export written to {a.out / 'export'}")


if __name__ == "__main__":
    main()
