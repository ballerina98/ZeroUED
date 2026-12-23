"""Run all experiments of one settings file:  python run_experiments.py experiments/wisig_sms.yaml

For every mode and every method in the file, split v2: per fold, the feature learner is trained on FIT only; the
epoch (KAN/CNN), the number of clusters K and the threshold are chosen on VAL; TEST is scored once, at the end.
TEST never helps choose anything. Results: <results_dir>/<name>/<variant>/<mode>_<method>/ (both set in the yaml)."""

import shutil
import traceback
import sys
# from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from data.load_manysig import load_manysig
from data.load_singleday import load_singleday
from data.data_split import make_folds_v2
from data.wisig_sms_data_load import load_wisig_sms
from data.oracle_sms import load_oracle_sms
from data.oracle_dms import load_oracle_dms
from detection.kmeans import KMeansDetector
from evaluation.metrics import evaluate
from feature_learning.cnn import CNN2DDecoder, CNN2DEncoder, CNN2DWithPCABranch, CNNDecoder, CNNEncoder, CNNWithPCABranch
from feature_learning.kan import KANDecoder, KANEncoder, KANWithPCABranch
from feature_learning.pca import PCAEncoder
from ml_approach.ae import AETrainer
from ml_approach.cl import CLTrainer
from ml_approach.dc import DCTrainer
from modality.raw_iq import raw_iq
from modality.constellation_2d import constellation_2d
from modality.spectrum import spectrum, spectrum_torch
from modality.spectrogram import spectrogram, spectrogram_torch

METHODS = [("pca", "none"), ("kan", "ae"), ("kan", "dc"), ("kan", "cl"),
            ("cnn", "ae"), ("cnn", "dc"), ("cnn", "cl"),
            ("cnn2d", "ae"), ("cnn2d", "dc"), ("cnn2d", "cl")]     # (feature learner, ML approach) pairs so far
METRICS = ["roc_auc", "f1", "precision", "recall", "accuracy", "ami", "nmi"]
FFT_INPUTS = {"spectrum": spectrum_torch, "spectrogram": spectrogram_torch}      # the inputs made with an FFT


def make_encoder(cfg, shape):
    """The feature learner that gets trained. This is the only part that differs between KAN and CNN.
    shape = one input: raw I/Q (2, 256), 2D picture (1, 60, 60), FFT (1, 256), spectrogram (1, 40, 28)."""
    if cfg["feature_learner"] == "kan":
        kan = KANWithPCABranch if cfg.get("pca_branch") else KANEncoder     # pca_branch: the old "SVD init"
        return kan(in_features=int(np.prod(shape)), n_features=cfg["n_features"],
                   grid_size=cfg["grid_size"], spline_order=cfg["spline_order"])

    if cfg["feature_learner"] == "cnn":
        if cfg.get("pca_branch"):                           # the old "SVD init", raw I/Q only
            return CNNWithPCABranch(n_features=cfg["n_features"])
        return CNNEncoder(n_features=cfg["n_features"], c_in=shape[0])

    if cfg["feature_learner"] == "cnn2d":                   # pictures: the old Simple_CNN_2D
        if cfg.get("pca_branch"):                           # the old "SVD init", 2D picture only
            return CNN2DWithPCABranch(n_features=cfg["n_features"], side=cfg["bins"])
        return CNN2DEncoder(n_features=cfg["n_features"], side=shape[1], width=shape[2],
                            channels=cfg.get("channels", (16, 32, 64, 128)))


def make_trainer(cfg, encoder, shape, to_input=None):
    """The ML approach that trains the encoder. This is the only part that differs between AE, DC and CL.
    to_input: CL on the FFT or spectrogram only, turns a changed I/Q window into the input."""
    if cfg["ml_approach"] == "ae":
        if cfg["feature_learner"] == "kan":
            decoder = KANDecoder(n_features=cfg["n_features"], out_features=int(np.prod(shape)),
                                 grid_size=cfg["grid_size"], spline_order=cfg["decoder_spline_order"])
        elif cfg["feature_learner"] == "cnn2d":             # the CNN2DEncoder backwards
            decoder = CNN2DDecoder(n_features=cfg["n_features"], side=shape[1], width=shape[2],
                                   channels=cfg.get("channels", (16, 32, 64, 128)))
        else:                                               # cnn: the CNNEncoder backwards
            decoder = CNNDecoder(n_features=cfg["n_features"], c_out=shape[0])
        return AETrainer(encoder, decoder, lr=cfg["lr"], batch_size=cfg["batch_size"],
                         noise_std=cfg["noise_std"], seed=cfg["seed"], device=cfg["device"])
    if cfg["ml_approach"] == "dc":
        # No head (as the old code): the 20 features are the scores of the groups, so there must be 20 groups.
        assert cfg["n_groups"] == cfg["n_features"], "DC without a head needs n_groups == n_features"
        return DCTrainer(encoder, n_groups=cfg["n_groups"], update_every=cfg["update_every"], lr=cfg["lr"],
                         batch_size=cfg["batch_size"], seed=cfg["seed"], device=cfg["device"])
    if cfg["ml_approach"] == "cl":
        return CLTrainer(encoder, n_features=cfg["n_features"], lr=cfg["lr"], batch_size=cfg["batch_size"],
                         temperature=cfg["temperature"], aug_std=cfg["aug_std"], seed=cfg["seed"],
                         device=cfg["device"], to_input=to_input)

def load_data(cfg):
    """(signals, meta) of the dataset named in the yaml."""
    if cfg["dataset"] == "wisig_sms":                       # built from the raw tars first if the .npz isn't there
        return load_wisig_sms(equalized=cfg["equalized"], transmitters=cfg["transmitters"], days=cfg.get("days"),
                              n=cfg["n_per_day"], path=cfg["data_file"], raw_root=cfg["raw_root"],
                              scenario=cfg.get("scenario", "sms"), version=cfg.get("version"))
    if cfg["dataset"] == "oracle_sms":                      # built from the raw recordings first if the .npz isn't there
        return load_oracle_sms(radios=cfg["transmitters"], distance=cfg["distance"], n=cfg["n_per_day"],
                               version=cfg["version"], path=cfg["data_file"], raw_root=cfg["raw_root"])
    if cfg["dataset"] == "oracle_dms":                      # built from the raw recordings first if the .npz isn't there
        return load_oracle_dms(radios=cfg["transmitters"], distance=cfg["distance"], n=cfg["n_per_day"],
                               path=cfg["data_file"], raw_root=cfg["raw_root"], version=cfg.get("version", "noneq"))
    if cfg["dataset"] == "singleday":
        return load_singleday(equalized=cfg["equalized"], receivers=cfg["receivers"])
    if cfg["dataset"] == "manysig":
        return load_manysig(equalized=cfg["equalized"], receivers=cfg["receivers"])
    raise ValueError(f"Unknown dataset: {cfg['dataset']}")


def make_input(cfg, signals, scale=None):
    """The modality: what the feature learner sees. No labels.
    scale=None: every signal by its own peak (the paper's Eq. 10); a number: every signal divided by that one number."""
    if cfg["modality"] == "raw_iq":
        return raw_iq(signals, norm=cfg["norm"]) if scale is None else raw_iq(signals / scale, norm="none")
    if cfg["modality"] == "constellation_2d":
        return constellation_2d(signals, bins=cfg["bins"], scale=scale)
    if cfg["modality"] == "spectrum":                       # here the scale is for the FFT values, not for I and Q
        return spectrum(signals, scale=scale)
    if cfg["modality"] == "spectrogram":
        return spectrogram(signals, scale=scale)
    raise ValueError(f"Unknown modality: {cfg['modality']}")

def val_aucs(scores, val_tx, val_devices):
    """ROC-AUC of each validation device's VAL signals against all known VAL signals (one number per device)."""
    known = ~np.isin(val_tx, val_devices)
    aucs = []
    for device in val_devices:
        pick = known | (val_tx == device)
        aucs.append(roc_auc_score(val_tx[pick] == device, scores[pick]))
    return aucs


def choose_k(cfg, z_fit, z_val, val_tx, val_devices):
    """For every K in the grid: K-means on FIT, score VAL, mean ROC-AUC over the validation devices.
    K = the best mean (the smaller K if two are exactly equal). Returns K, its detector, its VAL scores, the curve."""
    curve, fitted = [], {}
    for n_clusters in cfg["k_grid"]:
        detector = KMeansDetector(n_clusters=n_clusters, seed=cfg["seed"]).fit(z_fit)
        scores, _ = detector.score(z_val)
        aucs = val_aucs(scores, val_tx, val_devices)
        curve.append({"K": n_clusters, **{f"auc_{d}": a for d, a in zip(val_devices, aucs)},
                      "auc_mean": float(np.mean(aucs))})
        fitted[n_clusters] = (detector, scores)
    best = max(curve, key=lambda row: row["auc_mean"])
    for row in curve:
        row["chosen"] = row["K"] == best["K"]
    detector, scores = fitted[best["K"]]
    return best["K"], detector, scores, curve


def choose_threshold(cfg, val_scores, val_tx, val_devices):
    """The score above which a signal is called unknown (used by F1, precision, recall, accuracy)."""
    if cfg["threshold_rule"] == "val_q95":                  # 95% of the known VAL signals score at or below it
        threshold = float(np.quantile(val_scores[~np.isin(val_tx, val_devices)], 0.95))
        if threshold >= 1.0:
            # More than 5% of the known VAL signals lie beyond every FIT member of their cluster (score 1.0, the
            # highest possible). No cut can then give 5%; "> 1.0" would call nothing unknown. So every signal at
            # 1.0 is called unknown, and val_false_alarms (in folds.csv) shows the rate this gives on known VAL.
            threshold = float(np.nextafter(1.0, 0.0))
        return threshold
    if cfg["threshold_rule"] == "fixed":                    # the old rule: one number for everything
        return float(cfg["threshold"])
    raise ValueError(f"Unknown threshold rule: {cfg['threshold_rule']}")


def choose_on_val_then_test(cfg, z_fit, z_val, z_test, fold, val_tx, test_tx):
    """For one set of features: choose K and the threshold on VAL, then score TEST once."""
    n_clusters, detector, val_scores, curve = choose_k(cfg, z_fit, z_val, val_tx, fold["val_devices"])
    threshold = choose_threshold(cfg, val_scores, val_tx, fold["val_devices"])
    val_false_alarms = float(np.mean(val_scores[~np.isin(val_tx, fold["val_devices"])] > threshold))
    scores, clusters = detector.score(z_test)
    metrics = evaluate(scores, clusters, np.isin(test_tx, fold["unknown"]), test_tx, threshold)
    return {"K": n_clusters, "threshold": threshold, "val_false_alarms": val_false_alarms, **metrics}, curve


def run_method(cfg, x, tx, folds, out_dir):
    """One method on one mode, all folds. Writes validation.csv, epochs.csv (KAN/CNN), summary.csv and, last,
    folds.csv (one row per fold and epoch choice) into out_dir. Returns the folds table."""
    method = (cfg["feature_learner"], cfg["ml_approach"])
    if method not in METHODS:
        raise ValueError(f"Unknown feature learner + ML approach: {method}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, val_rows, epoch_rows = [], [], []
    for k, fold in enumerate(folds):

        if cfg.get("scaling", "per_window") == "fit":            # x = the signals; one number from this fold's FIT
            # scale = float(np.abs(x[fold["fit"]]).max())          # the largest |I or Q| of the FIT signals
            scale = float(np.percentile(np.abs(x[fold["fit"]]), 99.9))   # 99.9% of FIT |I or Q| values are below it
            iq_scale = scale                                     # CL on the FFT and spectrogram needs this one too
            if cfg["modality"] in FFT_INPUTS:                    # the same rule, but over the FFT values of FIT
                scale = float(np.percentile(make_input(cfg, x[fold["fit"]], scale=1.0), 99.9))            
            x_fit, x_val, x_test = (make_input(cfg, x[fold[part]], scale) for part in ("fit", "val", "test"))
        else:                                                    # x = the inputs, every signal by its own peak
            scale = None
            x_fit, x_val, x_test = x[fold["fit"]], x[fold["val"]], x[fold["test"]]
        val_tx, test_tx = tx[fold["val"]], tx[fold["test"]]
        unknown, val_devices = "+".join(fold["unknown"]), "+".join(fold["val_devices"])
        print(f"--- fold {k} (unknown {unknown}, validation {val_devices}): fit {len(x_fit)}, val {len(x_val)}, "
              f"test {len(x_test)}" + (f", scale {scale:.4g} (from FIT)" if scale is not None else ""))

        if method == ("pca", "none"):
            # One exact fit, nothing to choose about epochs.
            encoder = PCAEncoder(n_features=cfg["n_features"]).fit(x_fit)
            features = {"final": (0, encoder.encode(x_fit), encoder.encode(x_val), encoder.encode(x_test))}

        else:
            # KAN or CNN, trained on FIT only. Every eval_every epochs: the features of FIT, VAL and TEST are kept,
            # and the epoch is rated on VAL (K-means with k_for_epoch clusters, mean ROC-AUC of the validation
            # devices). TEST is not looked at here.
            torch.manual_seed(cfg["seed"])                    # same starting weights every run
            shape = x_fit[0].shape                            # one input, e.g. raw I/Q (2, 256)
            encoder = make_encoder(cfg, shape)
            if cfg.get("pca_branch"):
                encoder.fit_branch(x_fit)                     # PCA of the FIT signals, once, before training
            x_train, to_input = x_fit, None
            if cfg["ml_approach"] == "cl" and cfg["modality"] in FFT_INPUTS:
                # CL changes the I/Q windows exactly as for raw I/Q; then every view becomes an FFT or spectrogram
                if scale is None:
                    raise ValueError("CL on the FFT or spectrogram needs scaling: fit")
                x_train = raw_iq(x[fold["fit"]] / iq_scale, norm="none")
                to_input = lambda views: FFT_INPUTS[cfg["modality"]](views, scale / iq_scale)
            trainer = make_trainer(cfg, encoder, shape, to_input)
            kept = {}
            for epoch in range(1, cfg["n_epochs"] + 1):
                # loss = trainer.train_epoch(x_fit)
                loss = trainer.train_epoch(x_train)                
                if epoch % cfg["eval_every"] == 0 or epoch == cfg["n_epochs"]:
                    z = (encoder.encode(x_fit), encoder.encode(x_val), encoder.encode(x_test))
                    detector = KMeansDetector(n_clusters=cfg["k_for_epoch"], seed=cfg["seed"]).fit(z[0])
                    auc = float(np.mean(val_aucs(detector.score(z[1])[0], val_tx, fold["val_devices"])))
                    kept[epoch] = z
                    epoch_rows.append({"fold": k, "unknown": unknown, "epoch": epoch, "loss": loss, "val_auc": auc})
                    print(f"epoch {epoch:3d}  loss {loss:.5f}  VAL roc_auc (K={cfg['k_for_epoch']}) {auc:.3f}")
            rated = [r for r in epoch_rows if r["fold"] == k]
            best_epoch = max(rated, key=lambda r: (r["val_auc"], r["epoch"]))["epoch"]     # if tied, the later one
            features = {"val_epoch": (best_epoch, *kept[best_epoch]),                     # epoch chosen on VAL
                        "last_epoch": (cfg["n_epochs"], *kept[cfg["n_epochs"]])}          # no choice at all

        for choice, (epoch, z_fit, z_val, z_test) in features.items():
            result, curve = choose_on_val_then_test(cfg, z_fit, z_val, z_test, fold, val_tx, test_tx)
            rows.append({"fold": k, "unknown": unknown, "val_devices": val_devices, "choice": choice, "epoch": epoch,
                         **result})
            val_rows += [{"fold": k, "unknown": unknown, "choice": choice, "epoch": epoch, **row} for row in curve]
            print(f"{choice}: epoch {epoch}, K {result['K']}, threshold {result['threshold']:.3f}   "
                  + "  ".join(f"{m} {result[m]:.3f}" for m in METRICS))

    table = pd.DataFrame(rows)
    pd.DataFrame(val_rows).to_csv(out_dir / "validation.csv", index=False)    # the VAL curve over K, per fold
    if epoch_rows:
        pd.DataFrame(epoch_rows).to_csv(out_dir / "epochs.csv", index=False)  # the VAL rating of every epoch
    # Mean and std over the folds. PCA: "final". KAN/CNN: "val_epoch" (chosen on VAL) and "last_epoch".
    columns = METRICS + ["K", "threshold", "val_false_alarms"]
    summary = pd.concat({choice: group[columns].agg(["mean", "std"]).T for choice, group in table.groupby("choice")},
                        axis=1)
    summary.to_csv(out_dir / "summary.csv")
    print(summary.round(3))
    table.to_csv(out_dir / "folds.csv", index=False)       # written last: its presence means "this one is finished"
    return table


def mean_std(values, scale=1, digits=1):
    """'mean ± std' over the folds (just the mean when there is only one fold)."""
    if len(values) < 2:
        return f"{scale * values.mean():.{digits}f}"
    return f"{scale * values.mean():.{digits}f} ± {scale * values.std():.{digits}f}"


def overview_rows(table, mode, name):
    """One line per epoch choice for summary_all.csv: mean ± std over the folds, metrics in %."""
    rows = []
    for choice, group in table.groupby("choice"):
        row = {"mode": mode, "method": name, "choice": choice, "folds": len(group)}
        for m in METRICS:
            row[m] = mean_std(group[m], scale=100)
        row["K"] = mean_std(group["K"], digits=0)
        row["threshold"] = mean_std(group["threshold"], digits=3)
        row["val_false_alarms"] = mean_std(group["val_false_alarms"], scale=100)
        rows.append(row)
    return rows


def run(config_path, only=None):
    """Run one settings file. With a `variants` block, every variant (or only those named in `only`) one after the
    other: a variant = a few settings on top of the shared ones (data version, distance, modality, methods ...).
    Results: <results_dir>/<name>/<variant>/<mode>_<method>/, and summary_all.csv in each variant folder."""
    settings = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if settings["split"] != "v2":
        raise ValueError(f"This runner does split v2 only, not {settings['split']}")
    variants = settings.get("variants") or {"": {}}              # no variants block: the file as it is
    if only:
        missing = [v for v in only if v not in variants]
        if missing:
            raise ValueError(f"Not in {config_path}: {missing}. Its variants: {list(variants)}")
        variants = {v: variants[v] for v in only}

    top = Path(settings["results_dir"]) / settings["name"]       # the yaml's folder, e.g. results/2026-12-12/wisig_sms_all
    top.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, top / "config.yaml")             # keep the exact settings next to the results

    for variant, changes in variants.items():
        here = {**settings, **changes}                         # this variant's settings on top of the shared ones
        shared = {key: value for key, value in here.items()
                  if key not in ("modes", "methods", "method_settings", "variants")}
        out = top / variant if variant else top
        out.mkdir(parents=True, exist_ok=True)
        if variant:
            print(f"########## variant {variant}: {changes}")

        # Data and modality: once per variant, the same for every mode and method (the .npz is built first if needed).
        signals, meta = load_data(shared)
        if shared.get("scaling", "per_window") == "fit":        # scaled per fold, inside run_method (needs the FIT part)
            x = signals
        else:                                                    # per window: every signal by its own peak, once
            x = make_input(shared, signals)
        tx = meta["tx"].to_numpy()

        overview = []
        for mode in here["modes"]:
            # Folds: once per mode, the same for every method.
            folds = make_folds_v2(meta, mode, test_day=shared.get("test_day"), n_val_devices=shared["n_val_devices"],
                                  n_unknown=shared["n_unknown"], n_folds=shared.get("n_folds"),
                                  seed=shared["split_seed"], sizes=(shared.get("sizes") or {}).get(mode),
                                  val_per_fold=shared.get("val_per_fold", False))
            same_val = len({tuple(f["val_devices"]) for f in folds}) == 1
            print(f"===== mode {mode}: {len(folds)} folds, validation devices "
                  + (f"{folds[0]['val_devices']} (the same in every fold)" if same_val else "drawn per fold"))
            for name in here["methods"]:
                out_dir = out / f"{mode}_{name}"
                if (out_dir / "folds.csv").exists():                 # finished earlier today (the run was restarted)
                    print(f"===== mode {mode}, {name}: already done, skipped")
                    overview += overview_rows(pd.read_csv(out_dir / "folds.csv"), mode, name)
                    continue
                print(f"===== mode {mode}, {name}")
                cfg = {**shared, **here["method_settings"][name], "mode": mode}
                try:
                    table = run_method(cfg, x, tx, folds, out_dir)
                    overview += overview_rows(table, mode, name)
                except Exception:                                    # one failing method should not stop the others
                    error = traceback.format_exc()
                    print(error)
                    with open(out / "errors.txt", "a") as f:
                        f.write(f"===== mode {mode}, {name}\n{error}\n")

        overview = pd.DataFrame(overview)
        overview.to_csv(out / "summary_all.csv", index=False, encoding="utf-8-sig")   # one line per mode, method, epoch choice
        print(overview.to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or None)                     # optional: variant names, to run only those