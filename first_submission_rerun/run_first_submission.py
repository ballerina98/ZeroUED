"""Run the FIRST SUBMISSION's own code (git commit 9142ffd) on one of its configs, changing nothing that affects
the numbers. Start it from the folder that holds the old code (its src/, run_experiments.py):
    python <this file> <old-style config .yaml>

What this file adds, and why none of it changes a result:
  1. wandb, pywt, torchvision are imported by the old code but not used by DC + KAN on 2D (wandb only logs
     online, torchvision is for ViT and CL augmentations) -> empty stand-ins, so nothing has to be installed.
  2. h5py: the data file is the same arrays saved as .npz (make_oracle_62ft_arrays.py) -> a reader for it.
  3. KMeans: the old code was run with scikit-learn 1.3.1 (reqs.txt), where KMeans tries 10 starts (n_init=10);
     newer versions try 1. So 10 is set back as the default.
  4. Speed: the old OracleDataset finds each device's largest |I| and |Q| again for EVERY picture it makes
     (a scan of all 64,000 slices each time). Here it is found once per device and kept: the same numbers.
  5. One printed line per check (fold, epoch, ROC-AUC, F1, AMI at K=200), so the log shows progress.
"""
import sys
import types

import numpy as np

# 1. stand-ins for packages that are imported but not used here
wandb = types.ModuleType("wandb")
wandb.init = wandb.log = wandb.finish = lambda *args, **kwargs: None
pywt = types.ModuleType("pywt")
torchvision = types.ModuleType("torchvision")
torchvision.transforms = types.ModuleType("torchvision.transforms")
torchvision.transforms.RandomRotation = None
torchvision.models = types.ModuleType("torchvision.models")
torchvision.models.vit_h_14 = torchvision.models.vit_b_16 = None


# 2. h5py: read the .npz with the same names (data_i, data_q, labels)
class _File:
    def __init__(self, path, *args, **kwargs):
        self.ds = np.load(path)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.ds.close()

    def __getitem__(self, name):
        return self.ds[name]


h5py = types.ModuleType("h5py")
h5py.File = _File
sys.modules.update({"wandb": wandb, "pywt": pywt, "torchvision": torchvision, "h5py": h5py,
                    "torchvision.transforms": torchvision.transforms, "torchvision.models": torchvision.models})
sys.path.insert(0, ".")                                     # the old code's folder (src/)

import yaml                                                 # noqa: E402
from sklearn.cluster import KMeans as _KMeans               # noqa: E402

import src.metrics                                          # noqa: E402
import src.trainers                                         # noqa: E402
from src import config_manager                              # noqa: E402
from src.datasets import OracleDataset                      # noqa: E402


# 3. KMeans with 10 starts by default, as scikit-learn 1.3.1
def KMeans(*args, **kwargs):
    kwargs.setdefault("n_init", 10)
    return _KMeans(*args, **kwargs)


src.metrics.KMeans = KMeans
src.trainers.KMeans = KMeans

# 4. OracleDataset: each device's largest |I| and |Q| found once (the old __getitem__ found it for every picture)
_old_init, _old_getitem = OracleDataset.__init__, OracleDataset.__getitem__


def _init(self, *args, **kwargs):
    _old_init(self, *args, **kwargs)
    self.max_i = {lab: np.abs(self.data_i_saved[self.labels_saved == lab]).max() for lab in np.unique(self.labels_saved)}
    self.max_q = {lab: np.abs(self.data_q_saved[self.labels_saved == lab]).max() for lab in np.unique(self.labels_saved)}


def _getitem(self, idx):
    if self.modality != 'iq_const':
        return _old_getitem(self, idx)
    label = self.labels[idx]                                # from here on: the old iq_const code, line by line
    i_samples = self.data_i[idx] / self.max_i[label]
    q_samples = self.data_q[idx] / self.max_q[label]
    i_samples = (i_samples + 1) / 2 * 100
    q_samples = (q_samples + 1) / 2 * 100
    i_indices = np.clip(i_samples.astype(int), 0, 99)
    q_indices = np.clip(q_samples.astype(int), 0, 99)
    sample = np.zeros((1, 100, 100))
    np.add.at(sample[0], (i_indices, q_indices), 1)         # = the old loop: one count per point
    sample = sample[:, 20:80, 20:80].astype(np.float32)
    return (sample, self.devices_map[label], idx) if self.return_indices else (sample, self.devices_map[label])


OracleDataset.__init__, OracleDataset.__getitem__ = _init, _getitem

# 5. One line in the log at every check (the old code prints nothing; it only writes logs/.../metrics.json)
_old_report = config_manager.report


def _report(metrics, trainer, exp_config, fold, iteration, epoch, *args):
    print(f"fold {fold}  epoch {epoch:3d}  loss {metrics['loss']:.4f}  ROC-AUC {metrics['200_roc_auc']:.3f}  "
          f"F1 {metrics['200_f1']:.3f}  AMI {metrics['200_nmi']:.3f}", flush=True)
    _old_report(metrics, trainer, exp_config, fold, iteration, epoch, *args)


config_manager.report = _report

if __name__ == "__main__":
    with open(sys.argv[1]) as f:                            # as the old run_experiments.py
        yaml_config = yaml.full_load(f)
    configs, params = config_manager.parse_configs(yaml_config, '')
    for config, param in zip(configs, params):
        config['params_set'] = param
        config_manager.evauate_config(config)