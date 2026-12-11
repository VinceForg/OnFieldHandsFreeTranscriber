# OnFieldHandsFreeTranscriber

Ambulance voice-capture proof of concept. A Nexys 4 FPGA listens for a keyword
("marvin") and sends an interrupt to an ESP32-S3 watch, which records, suppresses
noise, and uploads audio every 30 s to a computer for transcription.

This repository holds the **FPGA code** and the **keyword-detection AI pipeline**.

| Folder | What |
|---|---|
| `fpga/rtl/` | Verilog: PDM mic (2.0 MHz) -> 4-stage CIC decimator -> 16 kHz 16-bit audio -> packetizer -> UART TX (500 000 baud) to the PC; LED level meter |
| `fpga/sim/` | `tb_audio_uart.v` - self-checking testbench for baudrate + packetizer + transmitter (prints PASS/FAIL) |
| `fpga/model_export/` | Trained int8 network for the FPGA: weight/bias/requant ROMs (`.mem` for `$readmemh`, `.coe` for Block Memory Generator), `kws_params.vh`, `manifest.json` |
| `ai_pipeline/` | Training pipeline: features -> CNN -> BN folding -> quantization-aware training -> integer export -> bit-exact golden model -> evaluation -> RTL test vectors. Run `run_train.py` |
| `tools/uart_capture.py` | PC side of the FPGA audio link: checks the stream, records WAVs, records keyword clips and noise for training |

## Status

| Part | State |
|---|---|
| Mic + CIC decimator + UART audio stream | Working on hardware (16 kHz, no packet loss) |
| Keyword model | Trained: 97.17 % validation accuracy; integer model identical to the quantization-aware model (97.17 %) |
| Streaming evaluation (120 min, clean to 0 dB SNR with recorded siren noise) | 96.96 % +- 1.3 % detection at margin 0.0 (57.5 false alarms/h); 93.16 % at margin 1.0 (8.5/h) |
| FPGA feature extractor, CNN engine, trigger logic | Not built yet - verify against `ai_pipeline` test vectors (`STEP = "testvectors"`) |

`fpga/model_export/` currently uses trigger margin 1.0 (`TRIG_MARGIN = 97203`).
To export with margin 0.0: set `MARGIN = 0.0`, `STEP = "export"` in `ai_pipeline/run_train.py`.

## Clocks and formats

- Mic clock: 100 MHz / 50 = 2.0 MHz. CIC: R = 125, N = 4, 30-bit, output `>>> 12`, saturated -> 16 000 samples/s.
- UART: 2.0 MHz / 4 = 500 000 baud, 8N1. Packet: `A5 5A <counter> <32 x int16 little-endian>` (67 bytes).
- Network: 49 x 32 int8 log-mel input, 4 x conv3x3 (8-16-32-32) with ReLU and max-pool, global sum-pool, 3-class output (silence / unknown / keyword). ~15 k weights, 1.22 M MACs per inference.

## Not in this repository

- `Nexys-4-Master.xdc` (constraints) - add it to `fpga/constraints/`.
- Speech Commands dataset and the FPGA-mic recordings (downloaded/recorded locally).

*AI-use disclosure: parts of this code and documentation were produced with Claude (Anthropic).*
