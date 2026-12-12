"""Read the old code's logs (one metrics.json per fold and checked epoch) and give the numbers the way the first
submission reported them: per checked epoch, mean over the folds; then the epoch with the best mean ROC-AUC.
That choice looks at the TEST metrics (as the paper did); the last epoch is shown too, as a choice without it.
The old code's "nmi" is adjusted_mutual_info_score, so it is shown as AMI.
    python summarize_first_submission.py logs/DC_KAN_2D_SVD
"""
import json
import sys
from pathlib import Path

import pandas as pd

K = 200                                                     # clusters_numbers in the config
rows = []
for f in Path(sys.argv[1]).rglob("metrics.json"):
    parts = f.relative_to(sys.argv[1]).parts                # Oracle / fold / approach / extractor / ... / epoch / metrics.json
    m = json.loads(f.read_text())
    rows.append({"fold": int(parts[1]), "epoch": int(parts[-2]), "roc_auc": m[f"{K}_roc_auc"], "f1": m[f"{K}_f1"],
                 "precision": m[f"{K}_precision"], "recall": m[f"{K}_recall"], "ami": m[f"{K}_nmi"]})
t = pd.DataFrame(rows).sort_values(["epoch", "fold"])
print(f"{t.fold.nunique()} folds, epochs checked: {sorted(t.epoch.unique())}\n")

per_epoch = t.drop(columns="fold").groupby("epoch").agg(["mean", "std"]) * 100
per_epoch.columns = [f"{a}_{b}" for a, b in per_epoch.columns]
print("Per checked epoch, in % (mean and std over the folds):")
print(per_epoch[["roc_auc_mean", "roc_auc_std", "f1_mean", "f1_std", "ami_mean", "ami_std"]].round(1).to_string(), "\n")

for name, epochs in [("best epoch, all checked (every 5)", list(per_epoch.index)),
                     ("best epoch, every 15 (the paper's text)", [e for e in per_epoch.index if e % 15 == 0]),
                     ("last checked epoch", [per_epoch.index.max()])]:
    best = per_epoch.loc[epochs, "roc_auc_mean"].idxmax()
    r = per_epoch.loc[best]
    print(f"{name:40s} epoch {best:3d}:  ROC-AUC {r.roc_auc_mean:.1f} ± {r.roc_auc_std:.1f}   "
          f"F1 {r.f1_mean:.1f} ± {r.f1_std:.1f}   AMI {r.ami_mean:.1f} ± {r.ami_std:.1f}")
print("\nFirst submission, Table IV, DC KAN SVD Init, 2D:      ROC-AUC 71.5 ± 5.1   F1 41.1 ± 8.1   'NMI' (= AMI) 48.9 ± 1.7")