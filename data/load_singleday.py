"""Load the WiSig SingleDay subset: pick signals by transmitter, receiver and version.
Same file format as ManySig (see load_manysig.py), but 28 transmitters, 10 receivers, 1 day, 800 signals per box."""


import pickle
from pathlib import Path

import numpy as np
import pandas as pd


PKL = Path(__file__).parent / "raw" / "wisig_singleday" / "SingleDay.pkl"


def load_singleday(equalized, receivers, transmitters=None, days=None, path=PKL):
    """Return (signals, meta) for the chosen part of SingleDay. Same arguments and output as load_manysig.

    signals: float32 array (N, 256, 2) with I and Q, values as in the file (not normalized).
    meta:    table with one row per signal: tx, rx, day, idx (position within its box, 0-799).
    """
    with open(path, "rb") as f:
        ds = pickle.load(f)

    if receivers is None:                                   # None = all 10 receivers
        receivers = ds["rx_list"]
    if transmitters is None:                                # None = all 28 transmitters
        transmitters = ds["tx_list"]
    if days is None:                                        # SingleDay has only one day: 2021_03_23
        days = ds["capture_date_list"]
    e = ds["equalized_list"].index(1 if equalized else 0)   # where the equalized (or raw) version is

    blocks, rows = [], []
    for tx in transmitters:
        t = ds["tx_list"].index(tx)
        for rx in receivers:
            r = ds["rx_list"].index(rx)
            for day in days:
                d = ds["capture_date_list"].index(day)
                block = ds["data"][t][r][d][e]              # one box: 800 signals, (800, 256, 2)
                blocks.append(block.astype(np.float32))
                rows += [(tx, rx, day, i) for i in range(len(block))]

    signals = np.concatenate(blocks)                        # receiver 1-1 only: 28 boxes -> (22 400, 256, 2)
    meta = pd.DataFrame(rows, columns=["tx", "rx", "day", "idx"])
    assert len(signals) == len(meta)                        # stop if they don't match
    return signals, meta


if __name__ == "__main__":
    # Quick check: equalized, receiver 1-1, all 28 transmitters -> 22,400 signals, 800 per transmitter.
    signals, meta = load_singleday(equalized=True, receivers=["1-1"])
    print(signals.shape, signals.dtype)
    print(meta["tx"].value_counts())