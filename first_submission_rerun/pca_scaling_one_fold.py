"""The first submission's scaling leak, shown on one ORACLE fold with PCA.

Everything as the first submission's PCA row of Table IV (ORACLE, 62 ft, 2D constellation):
  windows : the first 2,000 slices of 256 samples of each recording (16 radios x 2 runs)
  split   : per run, the first 1,600 windows -> training (known radios only), the last 400 -> test (all 16 radios)
  fold    : 3 unknown radios (the old code's folds, below)
  picture : 100 x 100 grid over [-1, 1], cut to the middle 60 x 60, raw counts
  method  : PCA (20 features) fitted on training; K-means (K = 200) on training; a test window's score = how far out
            it lies in its nearest cluster; ROC-AUC (unknown = positive)
Only the scaling before the picture changes (I and Q separately, as the old code):
  per device   : the device's largest |I| and |Q| over all its 4,000 windows, training and test (the old code)
  fit on train : one largest |I| and |Q| over all training windows, the same for every window (no labels)
  per window   : the window's own largest |I| and |Q| (no labels)
Run from the repo root (the first run also builds data/processed/oracle_62ft_2000_dms.npz, ~130 MB):
    python -m first_submission_rerun.pca_scaling_one_fold
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from data.oracle_dms import RADIOS, load_oracle_dms
from detection.kmeans import KMeansDetector

FOLD = 4                                                    # 0-4: which of the old code's folds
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

device_max = {t: mag[tx == t].max(axis=(0, 1)) for t in RADIOS}           # per radio: largest |I|, |Q| (4,000 windows)
scales = {"per device (old code)": np.stack([device_max[t] for t in tx])[:, None, :],
          "fit on train": np.broadcast_to(mag[train].max(axis=(0, 1)), (len(tx), 1, 2)),
          "per window": mag.max(axis=1, keepdims=True)}


def picture(x, scale):
    """x: windows (N, 256, 2); scale: (N, 1, 2), the numbers I and Q are divided by -> pictures (N, 3600), old recipe."""
    cells = np.clip(((x / scale + 1) / 2 * 100).astype(int), 0, 99) - 20     # cell in the 100-grid, moved to the cut
    n, t = np.nonzero(((cells >= 0) & (cells < 60)).all(axis=-1))            # points inside the middle 60 x 60
    pics = np.zeros((len(x), 60, 60), np.float32)
    np.add.at(pics, (n, cells[n, t, 0], cells[n, t, 1]), 1)                   # count the points per cell
    return pics.reshape(len(x), -1)


print(f"fold {FOLD}: unknown {OLD_FOLDS[FOLD]}; training {train.sum()} windows, test {test.sum()} "
      f"({(test & is_unknown).sum()} unknown)")
for name, scale in scales.items():
    x_fit, x_test = picture(signals[train], scale[train]), picture(signals[test], scale[test])
    pca = PCA(n_components=20, random_state=0).fit(x_fit)
    detector = KMeansDetector(n_clusters=200, seed=0).fit(pca.transform(x_fit))
    scores, _ = detector.score(pca.transform(x_test))
    print(f"{name:22s} ROC-AUC {100 * roc_auc_score(is_unknown[test], scores):.1f}", flush=True)