"""Google Speech Commands v2 + your own recordings -> (audio, label) items.

    python -m kws.dataset --download --data-dir data      # ~2.3 GB, once

Classes: silence (0), unknown (1), keyword (2).
- keyword:  every clip of --keyword (default "marvin": a real wake word in the
            dataset, ~2.1k clips, and rarely said by accident in a call).
            Add your own clips of a custom phrase with --custom-dir; record
            several speakers, 1 s each, 16 kHz mono.
- unknown:  all other words (so "go", "stop", "left"... must NOT trigger).
- silence:  background-noise crops (the dataset's noise files + your siren folder).

Splits use the dataset's own validation_list.txt / testing_list.txt, which
are split BY SPEAKER — so test accuracy means "works for people the model
never heard", not "memorised these voices".
"""
from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import KEYWORD, SILENCE, UNKNOWN

SC_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SC_DIR = "speech_commands_v0.02"


def download_speech_commands(data_dir: Path) -> Path:
    root = Path(data_dir) / SC_DIR
    if (root / "testing_list.txt").exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    tgz = Path(data_dir) / "speech_commands_v0.02.tar.gz"
    if not tgz.exists():
        print(f"downloading {SC_URL} (~2.3 GB, one time only) ...")
        last = [-1]

        def progress(blocks, block_size, total):
            pct = int(100 * blocks * block_size / total) if total > 0 else 0
            if pct // 5 != last[0]:
                last[0] = pct // 5
                print(f"  {min(pct, 100)}%", flush=True)

        part = tgz.with_suffix(".part")
        urllib.request.urlretrieve(SC_URL, part, reporthook=progress)
        part.rename(tgz)  # only a complete download gets the final name
    print("extracting ...")
    with tarfile.open(tgz) as t:
        t.extractall(root)
    print("dataset ready")
    return root


def load_wav_int16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16-bit PCM")
        rate, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if rate != 16000:
        n = int(round(len(x) * 16000 / rate))
        x = np.interp(np.arange(n) * rate / 16000, np.arange(len(x)), x).astype(np.int16)
    return x


def load_noise_dirs(dirs: List[Path]) -> List[np.ndarray]:
    out = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.wav")):
            out.append(load_wav_int16(p).astype(np.float32))  # float32: half the memory per DataLoader worker
    return out


def _split_of_custom(path: Path) -> str:
    """Deterministic 80/10/10 split for custom clips (by file name hash).
    Better: name files <speaker>_<n>.wav and keep one speaker out for test."""
    h = int(hashlib.sha1(path.name.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else "val" if h < 20 else "train"


@dataclass
class Splits:
    keyword: Dict[str, List[Path]] = field(default_factory=lambda: {"train": [], "val": [], "test": []})
    unknown: Dict[str, List[Path]] = field(default_factory=lambda: {"train": [], "val": [], "test": []})

    def summary(self) -> str:
        return " | ".join(f"{s}: kw {len(self.keyword[s])} unk {len(self.unknown[s])}" for s in ("train", "val", "test"))


def build_splits(sc_root: Path, keyword: str, custom_dir: Optional[Path] = None) -> Splits:
    sc_root = Path(sc_root)
    val = set((sc_root / "validation_list.txt").read_text().split())
    test = set((sc_root / "testing_list.txt").read_text().split())
    sp = Splits()
    for word_dir in sorted(p for p in sc_root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for f in sorted(word_dir.glob("*.wav")):
            rel = f"{word_dir.name}/{f.name}"
            split = "test" if rel in test else "val" if rel in val else "train"
            (sp.keyword if word_dir.name == keyword else sp.unknown)[split].append(f)
    if custom_dir:
        for f in sorted(Path(custom_dir).glob("*.wav")):
            sp.keyword[_split_of_custom(f)].append(f)
    if not any(sp.keyword.values()):
        raise ValueError(f"no clips for keyword {keyword!r}")
    return sp


def epoch_items(sp: Splits, split: str, unknown_ratio: float, silence_ratio: float,
                rng: np.random.Generator) -> List[Tuple[Optional[Path], int]]:
    """Balanced list for one epoch: all keyword clips + a fresh random draw of unknowns/silence.
    WHY: unknowns outnumber the keyword ~40:1; without rebalancing the
    network learns 'always say unknown' and still scores 97% accuracy."""
    kw = [(p, KEYWORD) for p in sp.keyword[split]]
    n_unk = min(len(sp.unknown[split]), int(len(kw) * unknown_ratio))
    unk_idx = rng.choice(len(sp.unknown[split]), n_unk, replace=False)
    unk = [(sp.unknown[split][i], UNKNOWN) for i in unk_idx]
    sil = [(None, SILENCE)] * int(len(kw) * silence_ratio)
    items = kw + unk + sil
    rng.shuffle(items)
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--keyword", default="marvin")
    a = ap.parse_args()
    root = download_speech_commands(Path(a.data_dir)) if a.download else Path(a.data_dir) / SC_DIR
    print(build_splits(root, a.keyword).summary())


if __name__ == "__main__":
    main()
