"""Capture 16 kHz audio streamed from the Nexys 4 over its USB-UART.

    pip install pyserial numpy
    python -m tools.fpga_uart_capture --port COM5 check                      # is the audio right?
    python -m tools.fpga_uart_capture --port COM5 record --seconds 10 test.wav
    python -m tools.fpga_uart_capture --port COM5 clips --keyword marvin --speaker alex --count 50 \
           --out ../fpga_kws/data/custom
    python -m tools.fpga_uart_capture --port COM5 noise --minutes 5 --out ../fpga_kws/data/siren

(Linux/macOS port names look like /dev/ttyUSB1 or /dev/tty.usbserial-XXXX. The Nexys
shows TWO ports: one is JTAG, the other the UART — try the higher-numbered one.)

Wire format the FPGA must send (500,000 baud, 8N1 — 2.0 MHz / 4, exact on the Nexys FTDI chip):
    0xA5 0x5A <counter u8> <32 samples, int16 little-endian>      = 67 bytes per packet
    counter increments by 1 per packet (wraps 255 -> 0); a jump = packets lost.
At 16 kHz that is 500 packets/s = 33.5 kB/s, about 67 % of what 500 kbaud can carry.

The `check` mode answers "is the FPGA audio correct?":
  - measured sample rate (should be 16000 +- ~0.1 %) -> CIC decimation ratio is right
  - dropped packets (should be 0)                    -> UART/FIFO keeps up
  - DC offset, peak, clipping                         -> CIC bit growth / scaling is right
  - dominant frequency                                -> play a 1 kHz tone, should read ~1000 Hz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Settings for PyCharm's green Run button (used when the script is run with NO
# command-line arguments). Change these instead of setting up run configurations.
RUN_PORT = "auto"     # "auto" finds the Nexys UART port; or set it, e.g. "COM5"
RUN_ARGS = ["check", "--seconds", "5", "--save", "test.wav"]
# Other examples:
#   RUN_ARGS = ["record", "--seconds", "10", "speech.wav"]
#RUN_ARGS = ["clips", "--keyword", "marvin", "--speaker", "jade", "--count", "50", "--out", "custom"]
#RUN_ARGS = ["noise", "--minutes", "5", "--out", "siren"]
#   RUN_ARGS = ["raw"]     # troubleshooting: bytes per second + hex, no decoding
#   RUN_ARGS = ["ports"]   # list every serial port Windows sees
# ---------------------------------------------------------------------------

SYNC = b"\xA5\x5A"
SAMPLES_PER_PACKET = 32
PACKET_BYTES = 2 + 1 + 2 * SAMPLES_PER_PACKET
DEFAULT_BAUD = 500_000
FS = 16000


class PacketParser:
    """Turns an arbitrary byte stream into samples. Survives garbage, partial
    packets at start-up, and lost bytes (re-synchronises on the next 0xA5 0x5A)."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.last_counter = None
        self.packets = 0
        self.lost_packets = 0
        self.resyncs = 0

    def feed(self, data: bytes) -> np.ndarray:
        self.buf += data
        out: List[np.ndarray] = []
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                # keep a possible trailing 0xA5 that might start the next sync word
                if len(self.buf) > 1:  # only garbage here (a real packet always starts with sync)
                    self.resyncs += 1
                    del self.buf[:-1]
                break
            if i > 0:
                self.resyncs += 1
                del self.buf[:i]
            if len(self.buf) < PACKET_BYTES:
                break
            pkt = bytes(self.buf[:PACKET_BYTES])
            # A sync pattern can occur inside sample data by chance. Accept the
            # packet only if the NEXT packet (when available) also starts with sync.
            if len(self.buf) >= PACKET_BYTES + 2 and self.buf[PACKET_BYTES:PACKET_BYTES + 2] != SYNC:
                del self.buf[:1]  # false sync; search again from the next byte
                self.resyncs += 1
                continue
            del self.buf[:PACKET_BYTES]
            counter = pkt[2]
            if self.last_counter is not None:
                gap = (counter - self.last_counter - 1) % 256
                self.lost_packets += gap
            self.last_counter = counter
            self.packets += 1
            out.append(np.frombuffer(pkt[3:], dtype="<i2").copy())
        return np.concatenate(out) if out else np.zeros(0, np.int16)


def find_port() -> str:
    """Pick the Nexys 4's UART port. The board's FTDI chip (USB vendor 0x0403) shows
    up as two ports: interface A = JTAG (Vivado), interface B = the UART we want."""
    try:
        from serial.tools import list_ports  # type: ignore
    except ImportError as e:
        raise SystemExit("pip install pyserial") from e
    ports = list(list_ports.comports())
    ftdi = [p for p in ports if p.vid == 0x0403]
    if not ftdi:
        listing = "\n".join(f"  {p.device}: {p.description}" for p in ports) or "  (none)"
        raise SystemExit("No Nexys (FTDI) serial port found. Is the board plugged in and switched on?\n"
                         "Ports seen:\n" + listing)
    iface_b = [p for p in ftdi if (p.serial_number or "").upper().endswith("B")]

    def num(p):
        digits = "".join(c for c in p.device if c.isdigit())
        return int(digits) if digits else 0

    pick = iface_b[0] if iface_b else max(ftdi, key=num)
    print(f"using {pick.device} ({pick.description}); set RUN_PORT if this is the wrong one")
    return pick.device


class FpgaAudio:
    def __init__(self, port: str, baud: int = DEFAULT_BAUD):
        try:
            import serial  # type: ignore
        except ImportError as e:
            raise SystemExit("pip install pyserial") from e
        self.ser = serial.Serial(port, baud, timeout=0.05)
        print(f"opened {port} at {baud} baud")
        self.parser = PacketParser()

    no_data_timeout = 3.0   # seconds with zero bytes before giving up

    def read(self, seconds: float) -> Tuple[np.ndarray, float]:
        """Returns (samples, wall-clock seconds actually spent). Explains what is
        wrong instead of hanging when nothing (or garbage) arrives."""
        self.ser.reset_input_buffer()
        self.parser = PacketParser()
        want = int(seconds * FS)
        chunks, got, raw = [], 0, 0
        first = bytearray()
        t_open = last_data = time.time()
        t0 = None
        while got < want:
            data = self.ser.read(4096)
            now = time.time()
            if data:
                raw += len(data)
                last_data = now
                if len(first) < 32:
                    first += data[: 32 - len(first)]
                s = self.parser.feed(data)
                if len(s):
                    if t0 is None:
                        t0 = now
                    chunks.append(s)
                    got += len(s)
            elapsed = now - t_open
            if raw == 0 and elapsed > self.no_data_timeout:
                raise SystemExit(
                    f"\nNO BYTES AT ALL on {self.ser.port} in {self.no_data_timeout:g} s. Check, in order:\n"
                    "  1. The board is programmed with the NEW bitstream (Generate Bitstream, then Program Device).\n"
                    "  2. btnC (reset) is not pressed, and the board's power switch is on.\n"
                    "  3. Nothing else has the port open (PuTTY, Arduino IDE, another Python run).\n"
                    "  4. It's the right port. Run with RUN_ARGS = [\"ports\"] to list them.")
            if raw > 0 and got == 0 and elapsed > self.no_data_timeout:
                raise SystemExit(
                    f"\nBytes ARE arriving ({raw} so far) but no valid packets (no A5 5A sync).\n"
                    f"  First bytes: {first.hex(' ')}\n"
                    f"  Most likely the baud rate doesn't match: script uses {self.ser.baudrate}.\n"
                    "  FPGA baud = mic clock / 4 (2.0 MHz -> 500000). Run RUN_ARGS = [\"raw\"] for detail.")
            if raw > 0 and now - last_data > 2:
                raise SystemExit("stream stopped (no bytes for 2 s)")
        x = np.concatenate(chunks)[:want]
        return x, max(time.time() - (t0 or t_open), 1e-3)


def write_wav(path: Path, x: np.ndarray, fs: int = FS) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(np.asarray(x, dtype="<i2").tobytes())


def stats(x: np.ndarray, fs: int = FS) -> dict:
    xf = x.astype(np.float64)
    spec = np.abs(np.fft.rfft((xf - xf.mean()) * np.hanning(len(xf))))
    spec[:int(20 * len(xf) / fs)] = 0  # ignore < 20 Hz
    rms = np.sqrt(np.mean((xf - xf.mean()) ** 2)) + 1e-9
    return {
        "dc": float(xf.mean()),
        "peak": int(np.abs(x.astype(np.int32)).max()) if len(x) else 0,
        "clipped": int(np.sum(np.abs(x.astype(np.int32)) >= 32700)),
        "rms_dbfs": float(20 * np.log10(rms / 32768)),
        "dominant_hz": float(np.argmax(spec) * fs / len(xf)) if len(xf) else 0.0,
    }


def best_1s_window(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """1 s clip centred on the loudest 1 s of the recording (where the word is)."""
    if len(x) <= fs:
        return np.pad(x, (0, fs - len(x)))
    e = np.convolve(x.astype(np.float64) ** 2, np.ones(fs), mode="valid")
    s = int(np.argmax(e))
    return x[s:s + fs]


# ---------------------------------------------------------------------------
def cmd_check(dev: FpgaAudio, a) -> None:
    print(f"capturing {a.seconds:g} s ... (play a 1 kHz tone near the mic for the frequency check)")
    x, wall = dev.read(a.seconds)
    p = dev.parser
    st = stats(x)
    rate = len(x) / wall
    print(f"  measured rate   {rate:8.0f} Hz   {'OK' if abs(rate - FS) < 0.01 * FS else 'WRONG (check decimation ratio)'}")
    print(f"  packets         {p.packets}  lost {p.lost_packets}  resyncs {p.resyncs}   "
          f"{'OK' if p.lost_packets == 0 else 'LOSING DATA (FIFO/baud)'}")
    print(f"  DC offset       {st['dc']:8.0f}      {'OK' if abs(st['dc']) < 1000 else 'large DC: add a DC-removal stage'}")
    print(f"  peak / clipped  {st['peak']:8d} / {st['clipped']}   {'OK' if st['clipped'] == 0 else 'CLIPPING: shift fewer bits / reduce CIC gain'}")
    print(f"  level           {st['rms_dbfs']:8.1f} dBFS")
    print(f"  dominant freq   {st['dominant_hz']:8.1f} Hz")
    if a.save:
        write_wav(Path(a.save), x)
        print(f"  saved {Path(a.save).resolve()} — open it in Audacity and listen")


def cmd_raw(dev: FpgaAudio, a) -> None:
    """Lowest-level check: are ANY bytes arriving, how many per second, what do they look like?
    Expected with the FPGA streaming: ~33 500 bytes/s and lots of 'a5 5a' in the hex."""
    dev.ser.reset_input_buffer()
    for sec in range(int(a.seconds)):
        t0, n, first = time.time(), 0, b""
        while time.time() - t0 < 1.0:
            d = dev.ser.read(4096)
            if d and not first:
                first = d[:24]
            n += len(d)
        print(f"  second {sec + 1}: {n:6d} bytes   first: {first.hex(' ') if first else '-'}")
    print("  0 bytes      -> nothing reaches the PC (bitstream / port / reset)")
    print("  ~33 500 B/s  -> FPGA is streaming; if 'check' still fails, the bytes are wrong (baud/format)")


def cmd_record(dev: FpgaAudio, a) -> None:
    x, _ = dev.read(a.seconds)
    write_wav(Path(a.out), x)
    print(f"saved {Path(a.out).resolve()}  {stats(x)}")


def cmd_clips(dev: FpgaAudio, a) -> None:
    out = Path(a.out)
    existing = len(list(out.glob(f"{a.speaker}_*.wav")))
    print(f"Recording {a.count} clips of '{a.keyword}' from speaker '{a.speaker}' into {out}.")
    print("Press Enter, then say the word once. Type 'r' + Enter to redo the last clip, 'q' to quit.")
    n = existing
    while n < existing + a.count:
        cmd = input(f"[{n - existing + 1}/{a.count}] ready? ").strip().lower()
        if cmd == "q":
            break
        if cmd == "r" and n > existing:
            n -= 1
            print("  redoing previous clip")
        print("  >>> SAY IT <<<")
        x, _ = dev.read(a.window)
        clip = best_1s_window(x)
        st = stats(clip)
        if st["rms_dbfs"] < -50:
            print(f"  too quiet ({st['rms_dbfs']:.0f} dBFS), not saved — try again")
            continue
        if st["clipped"]:
            print(f"  clipped ({st['clipped']} samples), not saved — speak softer / further away")
            continue
        write_wav(out / f"{a.speaker}_{n:04d}.wav", clip)
        print(f"  saved {a.speaker}_{n:04d}.wav ({st['rms_dbfs']:.0f} dBFS)")
        n += 1


def cmd_noise(dev: FpgaAudio, a) -> None:
    out = Path(a.out)
    total = int(a.minutes * 60)
    for i in range(0, total, 60):
        secs = min(60, total - i)
        x, _ = dev.read(secs)
        p = out / f"{a.name}_{int(time.time())}.wav"
        write_wav(p, x)
        print(f"saved {p} ({secs} s, {stats(x)['rms_dbfs']:.0f} dBFS, lost packets {dev.parser.lost_packets})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="auto", help='e.g. COM5, or "auto"')
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("--seconds", type=float, default=5); c.add_argument("--save")
    r = sub.add_parser("record"); r.add_argument("--seconds", type=float, default=10); r.add_argument("out")
    k = sub.add_parser("clips")
    k.add_argument("--keyword", required=True); k.add_argument("--speaker", required=True)
    k.add_argument("--count", type=int, default=50); k.add_argument("--out", required=True)
    k.add_argument("--window", type=float, default=2.0, help="seconds recorded per prompt")
    w = sub.add_parser("raw"); w.add_argument("--seconds", type=float, default=5)
    sub.add_parser("ports")
    n = sub.add_parser("noise")
    n.add_argument("--minutes", type=float, default=5); n.add_argument("--out", required=True)
    n.add_argument("--name", default="noise")
    argv = sys.argv[1:] or ["--port", RUN_PORT, *RUN_ARGS]   # Run button -> settings above
    a = ap.parse_args(argv)
    if a.cmd == "ports":
        from serial.tools import list_ports  # type: ignore
        for p in list_ports.comports():
            print(f"  {p.device:8s} {p.description}   vid={hex(p.vid) if p.vid else '-'} serial={p.serial_number}")
        return
    if a.port == "auto":
        a.port = find_port()

    dev = FpgaAudio(a.port, a.baud)
    {"check": cmd_check, "record": cmd_record, "clips": cmd_clips, "noise": cmd_noise,
     "raw": cmd_raw}[a.cmd](dev, a)


if __name__ == "__main__":
    main()