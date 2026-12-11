# fpga_kws — keyword-spotting network for the Nexys 4

Produces the trained, int8-quantized CNN as ROM files for Vivado, a generated Verilog header, a bit-exact integer reference model, and per-layer test vectors for your RTL testbench. The design rationale is in `../docs/BREAKDOWN.md` §3.

```bash
pip install -r requirements.txt
pytest -q                                          # 29 tests, no PyTorch needed

# Full run (downloads ~2.3 GB Speech Commands; a GPU helps but CPU works)
scripts/run_pipeline.sh marvin data/siren          # data/siren = your ambulance noise .wav files

# Individual steps
python -m kws.dataset --download --data-dir data
python -m kws.train --data-dir data --keyword marvin --noise-dir data/siren --out runs/marvin
python -m kws.evaluate --export runs/marvin/export --data-dir data --keyword marvin \
       --noise-dir data/siren --snr clean 10 5 0 --sweep
python -m kws.export --checkpoint runs/marvin/qat.pt --out runs/marvin/export --margin 2.0
python -m kws.testvectors --export runs/marvin/export --out runs/marvin/tv --clips data/.../marvin/*.wav

# Start the RTL before training is done
python -m kws.export --random --out export_random
python -m kws.testvectors --export export_random --out tv_random --random 8
```

## Output files (`runs/<kw>/export/`)

| File | Width | Order | Use |
|---|---|---|---|
| `conv{1..4}_w.mem` | int8 | `[co][ci][ky][kx]` | conv weights ROM |
| `conv{1..4}_b.mem` | int32 | `[co]` | bias (accumulator init) |
| `conv{1..4}_m.mem`, `_s.mem` | u16, u8 | `[co]` | requant multiplier / shift |
| `fc_w.mem`, `fc_b.mem` | int8, int32 | `[k][c]`, `[k]` | classifier |
| `hann_q15.mem` | u16 | `[n]` | window ROM |
| `melfb_q16.mem` | u16 | `[m][k]` | mel filterbank ROM |
| `*.coe` | | | same data, for the Block Memory Generator |
| `kws_params.vh` | | | `` `include `` in your RTL: sizes, feature offset/shift, trigger settings |
| `manifest.json` | | | all of the above + float scales + summary (for the logbook) |

All `.mem` files are hex, one value per line, two's complement, for `$readmemh`.

## Integer semantics (the spec — see `kws/golden.py`)

```
conv:   acc = b[co] + Σ w[co,ci,ky,kx] · in[y+ky-1, x+kx-1, ci]     (zero padding)
        out = clamp((acc · M[co] + 2^(S[co]-1)) >>> S[co], 0, 127)
        if pool: 2×2 max, stride 2, odd edge dropped
head:   gap[c]   = Σ_{y,x} out4[y,x,c]
        logit[k] = fc_b[k] + Σ_c fc_w[k,c] · gap[c]
trigger every INFER_EVERY hops: hit = logit[KW] − max(other logits) ≥ TRIG_MARGIN
        fire when ≥ TRIG_K of last TRIG_WINDOW are hits; then TRIG_REFRACT inferences quiet
```

Activation tensors are stored **HWC**: index = `(y·W + x)·C + c`, with y = time frame and x = mel band.

Test vectors (`tv/<n>/`) contain the input, every `conv*_acc`, `conv*_out`, `pool*_out`, `gap` and `logits`. Compare layer by layer; the first mismatching layer is where the bug is.
