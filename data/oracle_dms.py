"""ORACLE (KRI-16Devices-RawData) cut as the first submission cut it for DMS: one distance, the 16 radios, both runs,
consecutive 256-sample slices from the start of each recording (slice i = samples 256*i ... 256*i+255), raw:
no alignment, no correction. Every radio loops the same 9,600-sample frame, so these slices are cuts of ONE
message at 75 different offsets (that is what the first submission called DMS on ORACLE).

Same layout as the WiSig files: "<radio>|<run>|noneq" -> float32 (n, 256, 2), I and Q.
load_oracle_dms gives the same output as load_wisig_sms: (signals, meta); "day" in meta is the run.

Build on its own, from the repo root (a few seconds: only the first n*256 samples of each file are read):
    python -m data.oracle_dms
"""
from pathlib import Path

import numpy as np
import pandas as pd

RADIOS = ["3123D52", "3123D54", "3123D58", "3123D64", "3123D65", "3123D70", "3123D76", "3123D78",
          "3123D79", "3123D7B", "3123D7D", "3123D7E", "3123D80", "3123D89", "3123EFE", "3124E4A"]
RUNS = ["run1", "run2"]
LENGTH = 256                                    # samples per slice, as the first submission


def make_oracle_dms(root, out, radios, distance, n):
    """The first n slices of every radio and run at this distance -> one .npz."""
    boxes = {}
    for radio in radios:
        for run in RUNS:
            f = Path(root) / f"{distance}ft" / f"WiFi_air_X310_{radio}_{distance}ft_{run}.sigmf-data"
            x = np.fromfile(f, dtype=np.complex128, count=n * LENGTH)    # complex128, although the metadata says cf32
            if len(x) < n * LENGTH:
                raise ValueError(f"{f} has fewer than {n * LENGTH} samples")
            w = x.reshape(n, LENGTH)                                     # row i = slice i, in time order
            boxes[f"{radio}|{run}|noneq"] = np.stack([w.real, w.imag], axis=-1).astype(np.float32)
            print(f"{radio} {run}: {n} slices", flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **boxes)


def load_oracle_dms(radios, distance, n, path, raw_root, version="noneq"):
    """Return (signals, meta), built first from the raw recordings if the .npz isn't there.
    signals: float32 (N, 256, 2), not normalized.   meta: tx (radio), rx, day (= run), idx (slice number)."""
    path = Path(path)
    if not path.exists():                                    # first run on this machine: build it
        make_oracle_dms(raw_root, path, radios, distance, n)

    blocks, rows = [], []
    with np.load(path) as ds:
        for radio in radios:
            for run in RUNS:
                block = ds[f"{radio}|{run}|{version}"]       # one box: (n, 256, 2)
                if len(block) != n:                          # built with other settings
                    raise ValueError(f"{radio}|{run} has {len(block)} slices, not {n}. Delete {path} to rebuild it.")
                blocks.append(block)
                rows += [(radio, "B210", run, i) for i in range(len(block))]

    signals = np.concatenate(blocks)                         # 16 radios x 2 runs x 1000 -> (32 000, 256, 2)
    meta = pd.DataFrame(rows, columns=["tx", "rx", "day", "idx"])
    return signals, meta


if __name__ == "__main__":
    for d in (2, 32, 62):
        make_oracle_dms("data/raw/oracle/KRI-16Devices-RawData", f"data/processed/oracle_{d}ft_1000_dms.npz",
                        RADIOS, distance=d, n=1000)