"""Build a ManySig-like set from raw WiSig - SMS version, receiver 1-1, with WiSig's own steps (wisig_sms_preprocessing.py).

For every transmitter and day: steps 1-3 on the whole recording, then
  NON-EQ = the first N kept packets, first 256 samples each         (as ManySig: N = 1000)
  EQ     = the first N kept packets that pass 4.1-4.7, 256 samples   (packets that fail 4.2 are skipped)
  ARAW   = the same packets as EQ, aligned only: EQ without 4.3-4.6 (no frequency offset, no channel)
Step 5 (drop transmitters with <= 3 packets) is applied; a transmitter-day with fewer than N
packets is kept with what it has, and the summary says so.

Output: one .npz with, per box "<tx>|<day>":
  <tx>|<day>|noneq       float32 (N, 256, 2)  I and Q
  <tx>|<day>|eq          float32 (N, 256, 2)
  <tx>|<day>|araw        float32 (N, 256, 2)  the same packets as eq, aligned only
  <tx>|<day>|eq_packet   int (N,)  which kept packet each EQ signal comes from (0 = first)
  <tx>|<day>|s, |f       int       start / end of every kept packet in the recording (MATLAB positions)
and a summary table (printed, and saved next to the .npz as .csv).

Two ways to use it:
  from code (the loader does this when the .npz is missing):
      from data.wisig_sms_make import make_wisig_sms
      make_wisig_sms(root, out, transmitters, days, n)
  on its own, from the repo root (about 20 s per device-day):
      python -m data.wisig_sms_make --root data/raw/wisig_raw --out data/processed/wisig_16tx_500.npz --tx 5-1 6-15 ... --n 500
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import wisig_sms_preprocessing as ws

DAYS = ["2021_03_01", "2021_03_08", "2021_03_15", "2021_03_23"]


def make_wisig_sms(root, out, transmitters, days=DAYS, n=1000):
    """Build the .npz (and its summary .csv) for these transmitters and days. Returns the summary table."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)            # e.g. data/processed/, made if it isn't there

    boxes, rows = {}, []
    for day in days:
        for tx, x in ws.read_recordings(root, day, transmitters):
            t0 = time.time()
            packets, table = ws.split_signal(x)                                   # steps 1-3
            if len(packets) <= 3:                                                 # step 5
                rows.append(dict(tx=tx, day=day, bursts=len(table["s"]), kept=len(packets), noneq=0, eq=0,
                                 eq_failed_before_n=0, note="dropped (<= 3 packets)"))
                continue
            ne = np.stack([ws.non_equalized(p) for p in packets[:n]])             # 4 NON-EQ
            eq, ar, used, failed = [], [], [], 0
            for j, p in enumerate(packets):                                       # 4 EQ, and the same packets aligned only
                e = ws.equalize_packet(p)
                if e is None:
                    failed += 1
                    continue
                eq.append(e)
                ar.append(ws.aligned_raw(p))                                      # same start, no CFO / channel steps
                used.append(j)

                if len(eq) == n:
                    break
            key = f"{tx}|{day}"
            boxes[f"{key}|noneq"] = ne
            boxes[f"{key}|eq"] = np.stack(eq) if eq else np.zeros((0, 256, 2), np.float32)
            boxes[f"{key}|araw"] = np.stack(ar) if ar else np.zeros((0, 256, 2), np.float32)
            boxes[f"{key}|eq_packet"] = np.array(used)
            boxes[f"{key}|s"] = table["s"][table["kept"]]
            boxes[f"{key}|f"] = table["f"][table["kept"]]
            rows.append(dict(tx=tx, day=day, bursts=len(table["s"]), kept=len(packets), noneq=len(ne), eq=len(eq),
                             eq_failed_before_n=failed, note="" if len(ne) == n else f"fewer than {n}"))
            print(f"{tx:6s} {day}: {len(table['s'])} bursts, {len(packets)} packets kept, "
                  f"{len(ne)} NON-EQ, {len(eq)} EQ ({failed} failed 4.2), {time.time() - t0:.0f} s", flush=True)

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
    ap.add_argument("--n", type=int, default=1000, help="signals per transmitter per day (ManySig: 1000)")
    args = ap.parse_args()
    make_wisig_sms(args.root, args.out, args.tx, args.days, args.n)