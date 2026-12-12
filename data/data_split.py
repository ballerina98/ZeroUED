"""Folds and train/test splits, built from the meta table only (never from the signals)."""


import numpy as np

def make_folds(meta, split):
    #### FOLD
    # 6 TX, 6 rounds of folding, in each round, different transmitter plays the 'new device'
    # Fold          Unknown (hidden during training)        Known (used for training)
    #   0           14-10                                   14-7, 20-15, 20-19, 6-15, 8-20
    #   1           14-7                                    14-10, 20-15, 20-19, 6-15, 8-20
    #   2           20-15                                   14-10, 14-7, 20-19, 6-15, 8-20
    #   3           20-19                                   14-10, 14-7, 20-15, 6-15, 8-20
    #   4           6-15                                    14-10, 14-7, 20-15, 20-19, 8-20
    #   5           8-20                                    14-10, 14-7, 20-15, 20-19, 6-15
    # the need for folding - if we hide only 6-15, it might give good results
    # but hiding 14-7, which may sound lot of like 14-10, would be hard to spot
    # so do for each fold, report score, and then average, with range from x to y
    # so each fold has dictionary - the name of unknown devices, and train/test row numbers - they point to signals

    #### SPLIT
    # 6 devices, 1000 signals per device * 4 days; 5 devices used in training, 1 is uknown
    # Because it's zero shot, that new device cannot have any signal - it was not seen in the training

    # old = V0 - as the old cold ran.   Train: the 5 known tx, all signals; 5*4 000=20 000
    #                                   Test: all 6tx, all signals; 6*4 000=24 000
    # new = V1 -                        Train: the 5 known tx, first 80% of every box (16 000)
    #                                   Test: all 6tx, 5*800 (known), + 1*800 from that one unknown - 
    #                                         Test logic follows from the paper, just with leak edited


    # [v0 + v1] Stop on a split name that doesn't exit, instead of guessing
    if split not in ("v0", "v1"):
        raise ValueError(f"Unknown split method: {split}")


    # [V1]- Mark the first 80% of every box. Same in every fold, so done once, before the loop
    #       Shuffle could put 2 consecutive signals one in train one in test, and those are most likely to look alike
    if split == "v1":
        box_size = meta.groupby(["tx", "rx", "day"])["idx"].transform("size")
        early = (meta["idx"]<0.8*box_size).to_numpy()

    folds = []

    # [v0 + v1]-    One fold per tx, in each fold, that tx is the unknown one
    for unknown in meta["tx"].unique():
        known = (meta["tx"] != unknown).to_numpy()

        if split == "v0":
            # [v0]
            train = known
            test = np.ones(len(meta), dtype=bool)
        elif split == "v1":
            train = known & early
            test = ~early

        train_rows = np.flatnonzero(train)
        test_rows = np.flatnonzero(test)

        # [v0 + v1] The unknown transmitter is never in training.
        assert unknown not in set(meta["tx"].iloc[train_rows])
        # [v1] No signal in both train and test. (v0 would fail this on purpose: that's the old leak.)
        if split == "v1":
            assert not np.intersect1d(train_rows, test_rows).size

        # [v0 + v1]
        folds.append({"unknown": unknown, "train": train_rows, "test": test_rows})
    return folds


# ------------------------------------------------------------------------------------------------------------
# V2 - WiSig SMS from raw (16 devices x 4 days x 500 signals): 3 validation devices, the others take turns
# as the unknown. FIT / VAL / TEST per fold.
# ------------------------------------------------------------------------------------------------------------

# How many signals of each device-day get each role, by time (idx = recording order inside the box).
# Every device gives 80/10/10 of the 1,668 signals it uses: 1,332 fit, 168 val, 168 test.
#   Mode A (4 days pooled): per day 333 fit (idx 0-332), 42 val (idx 333-374), 42 test = the last 42 of the day.
#                           The 83 in between are not used: a gap, so no test signal is a close neighbour of a
#                           fit or val signal (neighbours 1-2 apart look more alike, beyond about 10 they don't).
#   Mode B (new day):       the 3 other days: 444 fit (idx 0-443), 56 val (idx 444-499) per day;
#                           the test day: the last 168.
SIZES = {"A": (333, 42, 42), "B": (444, 56, 168)}


def device_order(tx):
    # "5-1" -> (5, 1), so 5-1 comes before 10-11 (plain text order would put 10-11 first)
    if "-" not in tx:                                   # ORACLE serials ("3123D52"): plain text order
        return (tx,)
    row, col = tx.split("-")
    return int(row), int(col)


def signal_roles(meta, mode, test_day, sizes=None):
    """The role of every signal (row of meta): 'fit', 'val', 'test' or '' (not used). The same in every fold."""
    n_fit, n_val, n_test = sizes or SIZES[mode]             # sizes: per recording, from the yaml (else SIZES)
    idx = meta["idx"].to_numpy()
    box_size = meta.groupby(["tx", "rx", "day"])["idx"].transform("size").to_numpy()
    role = np.full(len(meta), "", dtype=object)
    if mode == "A":
        assert (box_size >= n_fit + n_val + n_test).all(), "a box is too small for mode A"
        role[idx < n_fit] = "fit"
        role[(idx >= n_fit) & (idx < n_fit + n_val)] = "val"
        role[idx >= box_size - n_test] = "test"
    else:
        on_test_day = (meta["day"] == test_day).to_numpy()
        assert on_test_day.any(), f"no signals on the test day {test_day}"
        assert (box_size[~on_test_day] >= n_fit + n_val).all(), "a box is too small for mode B"
        assert (box_size[on_test_day] >= n_test).all(), "a test-day box is too small for mode B"
        role[~on_test_day & (idx < n_fit)] = "fit"
        role[~on_test_day & (idx >= n_fit) & (idx < n_fit + n_val)] = "val"
        role[on_test_day & (idx >= box_size - n_test)] = "test"
    return role


def make_folds_v2(meta, mode, test_day=None, n_val_devices=3, n_unknown=1, n_folds=None, seed=0, sizes=None,
                  val_per_fold=False):
    """Folds for the WiSig SMS set, from meta only.

    mode:          "A" = the 4 days pooled; "B" = fit and val from the other days, test from test_day.
    test_day:      mode B only; None = the last day.
    n_val_devices: how many devices are used only in VAL, as pretend-unknowns (drawn at random with seed).
    n_unknown:     unknown devices per fold; each device is unknown in at most one fold.
    n_folds:       None = all (13 with 16 devices, 3 for validation and 1 unknown per fold; 16 with val_per_fold);
                   a smaller number = the first n_folds of the shuffled order (also drawn with seed).
    val_per_fold:  False = the same validation devices in every fold (drawn once);
                   True  = every fold draws its own: first the unknowns (all different), then each fold's
                           validation devices from the devices that are not its unknown.
    Returns one dict per fold: unknown (list of devices), val_devices (list), and the row numbers of
    fit, val and test (they point into meta and into the signals).
    """
    if mode not in SIZES:
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "B" and test_day is None:
        test_day = sorted(meta["day"].unique())[-1]
    role = signal_roles(meta, mode, test_day, sizes)
    rng = np.random.default_rng(seed)
    devices = sorted(meta["tx"].unique(), key=device_order)
    if val_per_fold:
        # Every fold its own split: all devices in a shuffled order, cut into groups of n_unknown (group f is the
        # unknown of fold f), then each fold's validation devices drawn from the devices that are not its unknown
        order = [devices[i] for i in rng.permutation(len(devices))]
        groups = [order[f * n_unknown:(f + 1) * n_unknown] for f in range(len(devices) // n_unknown)]
        if n_folds is not None:
            groups = groups[:n_folds]
        val_sets = [sorted(rng.choice([d for d in devices if d not in g], n_val_devices, replace=False).tolist(),
                           key=device_order) for g in groups]
    else:
        # The validation devices (the same in every fold), then the others in a shuffled order,
        # cut into groups of n_unknown; group f is the unknown of fold f
        val_devices = sorted(rng.choice(devices, n_val_devices, replace=False).tolist(), key=device_order)
        others = [tx for tx in devices if tx not in val_devices]
        order = [others[i] for i in rng.permutation(len(others))]
        groups = [order[f * n_unknown:(f + 1) * n_unknown] for f in range(len(others) // n_unknown)]
        if n_folds is not None:
            groups = groups[:n_folds]
        val_sets = [val_devices] * len(groups)

    tx = meta["tx"].to_numpy()
    day = meta["day"].to_numpy()
    folds = []
    for unknown, val_devices in zip(groups, val_sets):
        is_val_device = np.isin(tx, val_devices)
        is_unknown = np.isin(tx, unknown)

        is_known = ~is_val_device & ~is_unknown
        fit = np.flatnonzero(is_known & (role == "fit"))                       # known devices only
        val = np.flatnonzero((is_known | is_val_device) & (role == "val"))     # known + validation devices
        test = np.flatnonzero((is_known | is_unknown) & (role == "test"))      # known + the unknown

        # Checks: the unknown only in TEST, the validation devices only in VAL, no signal in two sets,
        # and in mode B nothing from the test day in FIT or VAL
        assert not np.isin(tx[np.r_[fit, val]], unknown).any()
        assert not np.isin(tx[np.r_[fit, test]], val_devices).any()
        assert not (np.intersect1d(fit, val).size or np.intersect1d(fit, test).size
                    or np.intersect1d(val, test).size)
        if mode == "B":
            assert not (day[np.r_[fit, val]] == test_day).any()

        folds.append({"unknown": unknown, "val_devices": val_devices, "fit": fit, "val": val, "test": test})
    return folds


if __name__ == "__main__":
    import pandas as pd

    # Quick check of v2, no data needed: a meta table shaped like the WiSig SMS set (16 tx x 4 days x 500).
    TX16 = ["5-1", "6-15", "7-11", "7-14", "8-3", "8-8", "10-11", "10-17",
            "11-7", "12-20", "14-7", "14-10", "15-1", "16-16", "20-12", "20-19"]
    DAYS = ["2021_03_01", "2021_03_08", "2021_03_15", "2021_03_23"]
    meta16 = pd.DataFrame([(tx, "1-1", d, i) for tx in TX16 for d in DAYS for i in range(500)],
                          columns=["tx", "rx", "day", "idx"])
    for mode in ("A", "B"):
        folds = make_folds_v2(meta16, mode)
        print(f"---split: v2, mode {mode}: validation devices {folds[0]['val_devices']}, {len(folds)} folds")
        for fold in folds:
            print(f"unknown {fold['unknown']}  fit {len(fold['fit'])}  val {len(fold['val'])}  test {len(fold['test'])}")

    # Quick check on the data of v0 and v1 (same loader call): receiver 1-1, equalized.
    from data.load_manysig import load_manysig

    signals, meta = load_manysig(equalized=True, receivers=["1-1"])
    for split in ["v0", "v1"]:
        print(f"---split: {split}")
        for fold in make_folds(meta,split):
            unknown_in_test = (meta["tx"].iloc[fold["test"]]==fold["unknown"]).sum()
            print(f"unknown {fold['unknown']:6s} train {len(fold['train'])} test {len(fold['test'])}  "
                  f"(unknown in test: {unknown_in_test})")