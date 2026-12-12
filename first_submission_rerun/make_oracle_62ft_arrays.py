"""The first submission's ORACLE file (data_256_62ft.h5), made the same way as its create_oracle_dataset.py,
but saved as .npz (data_i, data_q float16 (N, 256); labels int (N, 2) = [device, run]), so h5py is not needed.

Same steps as create_dataset() in the old code, for every *.sigmf-data file of one distance folder:
  read float64 I/Q interleaved; skip sample_start (0 in these files); cut sample_count % 256 (0 here);
  I = even values, Q = odd values; the first 2000 slices of 256 samples; label = [device id, run number].
Files are taken in sorted order (the old code used glob order, which only changes the row order of the file).

    python make_oracle_62ft_arrays.py <folder with the 62ft .sigmf-data files> <out.npz>
"""
import glob
import json
import os
import sys

import numpy as np

DICT_LABEL_ID = {'3123D52': 0, '3123D54': 1, '3123D58': 2, '3123D64': 3, '3123D65': 4, '3123D70': 5,
                 '3123D76': 6, '3123D78': 7, '3123D79': 8, '3123D7B': 9, '3123D7D': 10, '3123D7E': 11,
                 '3123D80': 12, '3123D89': 13, '3123EFE': 14, '3124E4A': 15}       # as in create_oracle_dataset.py


def make_arrays(filedir, out, slice_length=256, max_examples=2000):
    all_i, all_q, all_labels = [], [], []
    for file_name in sorted(glob.glob(os.path.join(filedir, "*.sigmf-data"))):
        file_labels = os.path.basename(file_name).split('_')             # WiFi, air, X310, <serial>, 62ft, run1.sigmf-data
        device = DICT_LABEL_ID[file_labels[3]]
        burst_number = int(file_labels[5][3:4])
        with open(file_name[:-11] + ".sigmf-meta") as f:
            meta = json.load(f)
        sample_start = meta['_metadata']['captures'][0]['core:sample_start']
        sample_count = meta['_metadata']['annotations'][0]['core:sample_count']
        num_to_cut = sample_count % slice_length
        offset = sample_start + 2 * num_to_cut                             # old: data[sample_start:], then data[2*num_to_cut:]
        data = np.fromfile(file_name, dtype=np.float64, count=offset + 2 * max_examples * slice_length)[offset:]
        all_i.append(data[::2][:max_examples * slice_length].reshape(-1, slice_length))
        all_q.append(data[1::2][:max_examples * slice_length].reshape(-1, slice_length))
        all_labels.append(np.array([[device, burst_number]] * max_examples))
        print(os.path.basename(file_name), "device", device, "run", burst_number, flush=True)
    np.savez(out, data_i=np.concatenate(all_i).astype(np.float16), data_q=np.concatenate(all_q).astype(np.float16),
             labels=np.concatenate(all_labels).astype(int))
    print("saved", out)


if __name__ == "__main__":
    make_arrays(sys.argv[1], sys.argv[2])