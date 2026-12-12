"""Build a WiSig DMS set from raw, receiver 1-1: the same packets as the SMS set (wisig_sms_make.py), another part of them.

For every transmitter and day: steps 1-3 on the whole recording (wisig_sms_preprocessing.py, as for SMS), then
  DMS = from each of the first N kept packets, ONE 256-sample window at a random position from sample OFFSET on,
        inside the data symbols, so the content differs from packet to packet. Raw: no alignment, no
        frequency-offset correction, no equalization.
  cut="consecutive": instead, back-to-back 256-sample windows from sample OFFSET to the end of each packet, then
        the next packet (a window never spans two packets), until N windows: the WiSig version of the first
        submission's consecutive ORACLE slices. The summary counts the packets used.
A packet shorter than OFFSET + 256 samples is skipped and the next one is used (the summary counts them), so with
no skips the DMS packets are exactly the SMS NON-EQ packets (the first N kept).

Output: one .npz in the same layout as the SMS file, so wisig_sms_data_load.py reads it with equalized=False:
  <tx>|<day>|noneq        float32 (N, 256, 2)  I and Q of the DMS windows
  <tx>|<day>|dms_packet   int (N,)  which kept packet each window comes from (0 = first)
  <tx>|<day>|dms_start    int (N,)  where the window starts inside its packet (samples at 25 MS/s)
and a summary table (printed, and saved next to the .npz as .csv).

On its own, from the repo root (about 5 s per device-day):
    python -m data.wisig_dms_make --root data/raw/wisig_raw --out data/processed/wisig_16tx_500_dms.npz --tx 5-1 6-15 ... --n 500
"""
import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from data import wisig_sms_preprocessing as ws
from data.wisig_sms_make import DAYS

OFFSET = 1200      # first allowed start: past L-STF, L-LTF, L-SIG (500) with margin (the experiment tree proposed 500)
LENGTH = 256       # samples per window, as SMS


def make_wisig_dms(root, out, transmitters, days=DAYS, n=500, cut="random"):
    """Build the .npz (and its summary .csv) for these transmitters and days. Returns the summary table."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    boxes, rows = {}, []
    for day in days:
        for tx, x in ws.read_recordings(root, day, transmitters):
            t0 = time.time()
            packets, table = ws.split_signal(x)                                   # steps 1-3, as for SMS
            rng = np.random.default_rng(zlib.crc32(f"{tx}|{day}".encode()))     # own seed per box: same windows every run
            windows, used, starts, short = [], [], [], 0
            for j, p in enumerate(packets):
                if len(p) < OFFSET + LENGTH:                                      # too short for a data window
                    short += 1
                    continue
                if cut == "consecutive":                                          # back to back, to the packet's end
                    picks = range(OFFSET, len(p) - LENGTH + 1, LENGTH)
                else:                                                             # one, random, inside the data symbols
                    picks = [int(rng.integers(OFFSET, len(p) - LENGTH + 1))]
                for start in picks:
                    w = p[start:start + LENGTH]
                    windows.append(np.stack([w.real, w.imag], axis=-1).astype(np.float32))
                    used.append(j)
                    starts.append(start)
                    if len(windows) == n:
                        break
                if len(windows) == n:
                    break

            key = f"{tx}|{day}"
            boxes[f"{key}|noneq"] = np.stack(windows)
            boxes[f"{key}|dms_packet"] = np.array(used)
            boxes[f"{key}|dms_start"] = np.array(starts)
            rows.append(dict(tx=tx, day=day, kept=len(packets), windows=len(windows), packets_used=len(set(used)),
                             short_skipped=short, same_packets_as_sms=used == list(range(n))))
            print(f"{tx:6s} {day}: {len(packets)} packets kept, {len(windows)} windows from {len(set(used))} packets, "
                  f"{short} too short, {time.time() - t0:.0f} s", flush=True)

    # every transmitter-day asked for must have been found in its tar; stop here if not, instead of later
    found = {(r["tx"], r["day"]) for r in rows}
    missing = [(tx, day) for day in days for tx in transmitters if (tx, day) not in found]
    if missing:
        raise ValueError(f"not found in the tars: {missing}")

    np.savez(out, **boxes)
    summary = pd.DataFrame(rows)
    summary.to_csv(out.with_suffix(".csv"), index=False)
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with wifi_<day>/<k>.tar")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tx", nargs="+", required=True)
    ap.add_argument("--days", nargs="+", default=DAYS)
    ap.add_argument("--n", type=int, default=500, help="windows per transmitter per day")
    ap.add_argument("--cut", choices=["random", "consecutive"], default="random",
                    help="random: one window per packet; consecutive: back-to-back windows, then the next packet")
    args = ap.parse_args()
    make_wisig_dms(args.root, args.out, args.tx, args.days, args.n, args.cut)