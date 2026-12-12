"""KAN + "SVD init" (frozen PCA branch) + DC on one ORACLE fold, with a z-norm on the pictures, no labels anywhere.

The same data, split, fold and pictures as kan_dc_svd_scaling_one_fold.py, with the two label-free scalings only:
  fit on train : one largest |I| and |Q| over all training windows, the same for every window
  per window   : the window's own largest |I| and |Q|
Then the z-norm (scikit-learn StandardScaler): the mean and std of every picture cell, fitted on the training
pictures only, then applied to training and test. Then KAN + PCA branch + DC as before, K-means (K = 200), ROC-AUC.
Run from the repo root:
    python -m first_submission_rerun.kan_dc_svd_znorm_one_fold
"""
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from data.oracle_dms import RADIOS, load_oracle_dms
from detection.kmeans import KMeansDetector
from feature_learning.kan import KANWithPCABranch
from ml_approach.dc import DCTrainer

FOLD = 4                                                    # 0-4: which of the old code's folds
N_EPOCHS = 2                                                # the first submission trained 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OLD_FOLDS = {0: ["3123D64", "3123D70", "3123D78"], 1: ["3123D54", "3123D7B", "3123D80"],
             2: ["3123D58", "3123D7E", "3123D89"], 3: ["3123D52", "3123D76", "3123D79"],
             4: ["3123D7D", "3123EFE", "3124E4A"]}         # unknown radios per fold (3123D65 is never unknown)

signals, meta = load_oracle_dms(radios=RADIOS, distance=62, n=2000, path="data/processed/oracle_62ft_2000_dms.npz",
                                raw_root="data/raw/oracle/KRI-16Devices-RawData")
tx, idx = meta["tx"].to_numpy(), meta["idx"].to_numpy()    # radio, and window number inside its run (0-1999)
is_unknown = np.isin(tx, OLD_FOLDS[FOLD])
train = (idx < 1600) & ~is_unknown                          # first 1,600 of each run, known radios
test = idx >= 1600                                          # last 400 of each run, all 16 radios
mag = np.abs(signals)                                       # (64000, 256, 2): |I| and |Q|

scales = {"fit on train": np.broadcast_to(mag[train].max(axis=(0, 1)), (len(tx), 1, 2)),
          "per window": mag.max(axis=1, keepdims=True)}


def picture(x, scale):
    """x: windows (N, 256, 2); scale: (N, 1, 2), the numbers I and Q are divided by -> pictures (N, 3600), old recipe."""
    cells = np.clip(((x / scale + 1) / 2 * 100).astype(int), 0, 99) - 20     # cell in the 100-grid, moved to the cut
    n, t = np.nonzero(((cells >= 0) & (cells < 60)).all(axis=-1))            # points inside the middle 60 x 60
    pics = np.zeros((len(x), 60, 60), np.float32)
    np.add.at(pics, (n, cells[n, t, 0], cells[n, t, 1]), 1)                   # count the points per cell
    return pics.reshape(len(x), -1)


def roc_auc(encoder, x_fit, x_test):
    detector = KMeansDetector(n_clusters=200, seed=0).fit(encoder.encode(x_fit))
    return 100 * roc_auc_score(is_unknown[test], detector.score(encoder.encode(x_test))[0])


print(f"fold {FOLD}: unknown {OLD_FOLDS[FOLD]}; training {train.sum()} windows, test {test.sum()} "
      f"({(test & is_unknown).sum()} unknown); {N_EPOCHS} epochs on {DEVICE}")
for name, scale in scales.items():
    t0 = time.time()
    x_fit, x_test = picture(signals[train], scale[train]), picture(signals[test], scale[test])
    z = StandardScaler().fit(x_fit)                         # z-norm: mean and std of every cell, training pictures only
    x_fit, x_test = z.transform(x_fit).astype(np.float32), z.transform(x_test).astype(np.float32)
    torch.manual_seed(0)                                    # the same starting weights for every scaling
    encoder = KANWithPCABranch(in_features=3600, n_features=20, grid_size=10, spline_order=4).to(DEVICE)
    encoder.fit_branch(x_fit)                               # the "SVD init": PCA of the training pictures, frozen
    start = roc_auc(encoder, x_fit, x_test)
    trainer = DCTrainer(encoder, n_groups=20, update_every=20, lr=0.001, batch_size=50, seed=0, device=DEVICE)
    for epoch in range(N_EPOCHS):
        trainer.train_epoch(x_fit)
    print(f"{name + ' + z-norm':22s} ROC-AUC before training {start:.1f}, after {N_EPOCHS} epochs "
          f"{roc_auc(encoder, x_fit, x_test):.1f}   ({time.time() - t0:.0f} s)", flush=True)