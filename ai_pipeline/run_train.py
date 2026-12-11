"""Press Run in PyCharm. Change the settings below, not the code.

STEP = "train"        downloads Speech Commands (2.3 GB, first time only), trains,
                      converts to int8, exports the FPGA weight files, and checks the
                      integer model. Prints accuracy at the end.
STEP = "evaluate"     tests the exported INTEGER model (what the FPGA will compute):
                      accuracy per noise level + detections / false alarms per hour.
STEP = "export"       re-exports the FPGA files using MARGIN (pick it from the evaluate
                      sweep). Fast: no retraining.
STEP = "testvectors"  writes per-layer expected outputs for your Verilog testbench.
STEP = "all"          train, export, evaluate, testvectors in order.
"""
import sys
from pathlib import Path

# ----------------------------- settings ------------------------------------
KEYWORD    = "marvin"
CUSTOM_DIR = r"C:\Users\HiIAm\PycharmProjects\PythonProject6\custom"  # your FPGA-mic clips
NOISE_DIR  = r"C:\Users\HiIAm\PycharmProjects\PythonProject6\siren"   # your FPGA-mic noise
DATA_DIR   = "data"            # Speech Commands is downloaded here
OUT_DIR    = "runs/marvin"     # model, export/ (FPGA files), tv/ (test vectors)
EPOCHS     = 30                # float training epochs (5 for a quick smoke test)
QAT_EPOCHS = 10                # int8-aware fine-tuning epochs (2 for a quick test)
WORKERS    = 2                 # data-loading processes; 0 if you get multiprocessing errors
MARGIN     = 1.0               # trigger margin for STEP="export" (lower = more detections + more false alarms)
STREAM_MINUTES = 30            # evaluate: minutes of test audio per noise level (30 -> ~165 keywords each)
STEP       = "evaluate"
# ---------------------------------------------------------------------------


def run(step: str) -> None:
    if step == "train":
        from kws.train import main
        main(["--data-dir", DATA_DIR, "--keyword", KEYWORD, "--custom-dir", CUSTOM_DIR,
              "--noise-dir", NOISE_DIR, "--out", OUT_DIR, "--epochs", str(EPOCHS),
              "--qat-epochs", str(QAT_EPOCHS), "--workers", str(WORKERS)])
    elif step == "evaluate":
        from kws.evaluate import main
        main(["--export", f"{OUT_DIR}/export", "--data-dir", DATA_DIR, "--keyword", KEYWORD,
              "--custom-dir", CUSTOM_DIR, "--noise-dir", NOISE_DIR,
              "--snr", "clean", "10", "5", "0", "--stream-minutes", str(STREAM_MINUTES), "--sweep"])
    elif step == "export":
        from kws.export import main
        main(["--checkpoint", f"{OUT_DIR}/qat.pt", "--out", f"{OUT_DIR}/export", "--margin", str(MARGIN)])
    elif step == "testvectors":
        from kws.testvectors import main
        clips = sorted(Path(CUSTOM_DIR).glob("*.wav"))[:8]
        main(["--export", f"{OUT_DIR}/export", "--out", f"{OUT_DIR}/tv",
              "--clips", *map(str, clips), "--random", "4"])
    else:
        raise SystemExit(f"unknown STEP {step!r}")


if __name__ == "__main__":   # required on Windows: DataLoader workers re-import this file
    steps = ["train", "export", "evaluate", "testvectors"] if STEP == "all" else [STEP]
    for s in (sys.argv[1:] or steps):
        print(f"\n===== {s} =====")
        run(s)
