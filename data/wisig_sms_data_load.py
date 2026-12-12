"""Load the WiSig SMS set made from raw by wisig_sms_make.py: pick signals by transmitter, day and version.
Same output as load_manysig: (signals, meta). If the .npz isn't there yet, it is built first from the raw tars."""


from pathlib import Path

import numpy as np
import pandas as pd

from data.wisig_sms_make import DAYS, make_wisig_sms
from data.wisig_dms_make import make_wisig_dms


NPZ = Path(__file__).parent / "processed" / "wisig_16tx_500.npz"     # the built set
RAW = Path(__file__).parent / "raw" / "wisig_raw"                    # the raw tars: wifi_<day>/<k>.tar


def device_order(tx):
    # "5-1" -> (5, 1), so 5-1 comes before 10-11 (plain text order would put 10-11 first)
    row, col = tx.split("-")
    return int(row), int(col)


def load_wisig_sms(equalized, transmitters=None, days=None, n=None, path=NPZ, raw_root=RAW, scenario="sms", version=None):
    """Return (signals, meta) for the chosen part of the WiSig SMS file.

    equalized (True/False) has no default, so every experiment must state it.
    version: None = from equalized ("eq" / "noneq"); "araw" = aligned raw (the EQ packets, aligned only).
    transmitters and days: None = all that are in the file.
    n: signals per transmitter per day. Needed to build the file; when given, every box must have exactly n
       (so a file built earlier with other settings is not used by mistake).

    If the .npz isn't there, it is built first with make_wisig_sms(raw_root, path, transmitters, days, n),
    about 10 minutes for 16 transmitters x 4 days; later calls just load it.

    signals: float32 array (N, 256, 2) with I and Q, values as in the file (not normalized).
    meta:    table with one row per signal: tx, rx, day, idx (position within its box, 0-499, in time order).
             Row i of meta describes signals[i]. rx is always "1-1": the raw files are receiver 1-1 only.
    """
    path = Path(path)
    if not path.exists():                                    # first run on this machine: build it
        if transmitters is None or n is None:
            raise FileNotFoundError(f"{path} isn't there. To build it, give transmitters and n.")
        if scenario == "dms_consecutive":                    # DMS, back-to-back windows from the data symbols
            make_wisig_dms(raw_root, path, transmitters, days or DAYS, n, cut="consecutive")
        else:
            make = make_wisig_dms if scenario == "dms" else make_wisig_sms     # which part of the packets to cut
            make(raw_root, path, transmitters, days or DAYS, n)

    version = version or ("eq" if equalized else "noneq")
    with np.load(path) as ds:                                # one array per box and version, e.g. "14-10|2021_03_01|eq"
        boxes = [name.split("|")[:2] for name in ds.files if name.endswith("|noneq")]
        if transmitters is None:                             # all transmitters in the file
            transmitters = sorted({tx for tx, day in boxes}, key=device_order)
        if days is None:                                     # all days in the file
            days = sorted({day for tx, day in boxes})

        blocks, rows = [], []
        for tx in transmitters:                              # go through the boxes, one by one
            for day in days:
                name = f"{tx}|{day}|{version}"
                if name not in ds.files:                     # stop on a box that isn't there, instead of guessing
                    raise KeyError(f"{name} is not in {path}")
                block = ds[name]                             # one box: (500, 256, 2)
                if n is not None and len(block) != n:        # built with other settings
                    raise ValueError(f"{name} has {len(block)} signals, not {n}. Delete {path} to rebuild it.")
                blocks.append(block.astype(np.float32))      # put its signals on the pile
                rows += [(tx, "1-1", day, i) for i in range(len(block))]    # and write one label row per signal

    signals = np.concatenate(blocks)                         # 16 tx x 4 days x 500 -> (32 000, 256, 2)
    meta = pd.DataFrame(rows, columns=["tx", "rx", "day", "idx"])
    assert len(signals) == len(meta)                         # stop if they don't match
    return signals, meta


if __name__ == "__main__":
    # Quick check, from the repo root:  python -m data.wisig_sms_data_load
    # Builds data/processed/wisig_16tx_500.npz first if it isn't there (about 10 minutes), then loads both versions.
    TX16 = ["5-1", "6-15", "7-11", "7-14", "8-3", "8-8", "10-11", "10-17",
            "11-7", "12-20", "14-7", "14-10", "15-1", "16-16", "20-12", "20-19"]
    for equalized in (False, True):
        signals, meta = load_wisig_sms(equalized=equalized, transmitters=TX16, n=500)
        print("equalized" if equalized else "non-equalized", signals.shape, signals.dtype)
    print(meta.groupby(["tx", "day"]).size().unstack())