import subprocess
import sys
from pathlib import Path

import numpy as np

from kws.evaluate import make_stream, score_stream
from kws.export import export, load_export, read_mem, write_mem
from kws.features import FeatureExtractor, FeatureQuant
from kws.golden import StreamingKWS, forward_int, quantize_params, random_float_params

ROOT = Path(__file__).resolve().parents[1]


def test_mem_roundtrip_signed_and_unsigned(tmp_path):
    v = np.array([-128, -1, 0, 1, 127])
    write_mem(tmp_path / "a.mem", v, 8)
    assert (tmp_path / "a.mem").read_text().split() == ["80", "ff", "00", "01", "7f"]
    assert read_mem(tmp_path / "a.mem", 8, True).tolist() == v.tolist()
    write_mem(tmp_path / "b.mem", np.array([-2**31, 2**31 - 1]), 32)
    assert read_mem(tmp_path / "b.mem", 32, True).tolist() == [-2**31, 2**31 - 1]


def test_export_load_is_lossless(tmp_path):
    ip = quantize_params(random_float_params(1), FeatureQuant(-3.0, 4))
    export(ip, tmp_path)
    back = load_export(tmp_path)
    for a, b in zip(ip.convs, back.convs):
        assert (a.w == b.w).all() and (a.b == b.b).all() and (a.M == b.M).all() and (a.S == b.S).all()
    assert (ip.fc_w == back.fc_w).all() and (ip.fc_b == back.fc_b).all()
    assert back.margin_int == ip.margin_int
    feat = np.random.default_rng(0).integers(-128, 128, (49, 32)).astype(np.int8)
    assert (forward_int(ip, feat)[0] == forward_int(back, feat)[0]).all()
    vh = (tmp_path / "kws_params.vh").read_text()
    assert "N_FRAMES      = 49" in vh and "TRIG_MARGIN" in vh
    assert (tmp_path / "conv1_w.coe").read_text().startswith("memory_initialization_radix=16;")


def test_cli_random_export_and_testvectors(tmp_path):
    ex, tv = tmp_path / "export", tmp_path / "tv"
    r = subprocess.run([sys.executable, "-m", "kws.export", "--random", "--out", str(ex)], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, "-m", "kws.testvectors", "--export", str(ex), "--out", str(tv),
                        "--random", "3"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    case = tv / "000"
    for f in ["pcm.mem", "feat.mem", "conv1_out.mem", "pool1_out.mem", "conv4_out.mem", "gap.mem",
              "logits.mem", "class.txt"]:
        assert (case / f).exists(), f
    assert len((case / "feat.mem").read_text().split()) == 49 * 32
    assert len((case / "conv1_out.mem").read_text().split()) == 49 * 32 * 8
    assert len((case / "pool3_out.mem").read_text().split()) == 6 * 4 * 32
    # the dumped features, run through the golden model, reproduce the dumped logits
    p = load_export(ex)
    feat = read_mem(case / "feat.mem", 8, True).reshape(49, 32).astype(np.int8)
    assert (forward_int(p, feat)[0] == read_mem(case / "logits.mem", 32, True)).all()
    assert (tv / "stream" / "pcm.mem").exists() and (tv / "stream" / "expected_fires.txt").exists()


def test_stream_scoring():
    events = [(1000, 17000), (100000, 116000)]
    fires = [16000, 16500, 200000]
    hits, misses, fas = score_stream(fires, events)
    assert (hits, misses, fas) == (1, 1, 2)


def test_streaming_runs_and_detects_an_obvious_pattern():
    # Hand-built "detector": a model whose keyword logit is driven by loudness.
    # Just checks the plumbing: features -> sliding window -> FSM -> fires near events.
    fp = random_float_params(2)
    fp.fc_w[:] = 0
    fp.fc_b[:] = 0
    fp.fc_w[2, :] = 1.0  # keyword logit = mean activation
    fp.fc_b[2] = -0.02
    fp.fc_b[1] = 0.0
    ip = quantize_params(fp, FeatureQuant(-8.0, 3))
    rng = np.random.default_rng(0)
    loud = [np.clip(rng.normal(0, 8000, 16000), -32768, 32767).astype(np.int16) for _ in range(3)]
    quiet = [np.zeros(16000, np.int16)]
    x, events = make_stream(loud, quiet, [], 1.0, None, rng)
    fires = StreamingKWS(ip).run(x)
    hits, misses, fas = score_stream(fires, events)
    assert len(events) >= 3
    assert hits >= len(events) - 1


def test_margin_replay_matches_full_rerun():
    """The fast sweep (one network pass + FSM replay) must give exactly the same
    fires as re-running the whole streaming detector for each margin."""
    from kws.golden import fires_from_margins
    from kws.config import TriggerConfig
    fp = random_float_params(2)
    fp.fc_w[:] = 0
    fp.fc_b[:] = 0
    fp.fc_w[2, :] = 1.0
    fp.fc_b[2] = -0.02
    ip = quantize_params(fp, FeatureQuant(-8.0, 3))
    rng = np.random.default_rng(1)
    loud = [np.clip(rng.normal(0, 8000, 16000), -32768, 32767).astype(np.int16) for _ in range(3)]
    x, _ = make_stream(loud, [np.zeros(16000, np.int16)], [], 1.0, None, rng)
    tcfg = TriggerConfig()
    _, margins = StreamingKWS(ip).run(x, return_margins=True)
    vals = sorted({m for _, m in margins})
    for mi in [1, vals[len(vals) // 4], vals[len(vals) // 2], vals[-1]]:
        mi = max(1, int(mi))
        assert fires_from_margins(margins, tcfg, mi) == StreamingKWS(ip, margin_int=mi).run(x)
