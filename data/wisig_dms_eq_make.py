"""WiSig DMS windows with the channel taken out, receiver style: every OFDM symbol on its own.

Same packets, and the same places in them, as data/processed/wisig_16tx_500_dms_consecutive.npz (500 windows of 256
samples per card and day, back to back from sample 1200 on). Every window is kept twice:
    noneq = as received (the DMS file used so far)
    eq    = the same samples after the whole packet was equalized symbol by symbol, as a WiFi receiver does:
              4.1 25 -> 20 MS/s   4.2 find the start   4.3 frequency offset out   4.4 channel and noise from the L-LTF
              (all four as WiSig, in data/wisig_sms_preprocessing.py), then for every 80-sample OFDM symbol after the
              preamble (the SIGNAL field and the data symbols):
                  drop the 16-sample cyclic prefix, FFT, multiply the 52 used subcarriers by WiSig's MMSE weights
                  (DC and the band edges set to 0, as WiSig), inverse FFT, put the prefix back
              4.6 frequency offset back in (as WiSig)   4.7 20 -> 25 MS/s
            No pilot phase tracking: it would also take out the slow phase drift of the card's oscillator, which the
            SMS EQ signals keep.
A packet whose start 4.2 doesn't find is skipped (the same packets SMS EQ skips), and the next one is used.

From the repo root:   python -m data.wisig_dms_eq_make
Writes data/processed/wisig_16tx_500_dms_consecutive_eqsym.npz (+ .csv), in the same layout as the DMS file, so
wisig_sms_data_load.py reads the "eq" windows when equalized is true and the "noneq" ones when false.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import wisig_sms_preprocessing as ws
from data.wisig_sms_make import DAYS

# --- Settings
TX = ["5-1", "6-15", "7-11", "7-14", "8-3", "8-8", "10-11", "10-17",
      "11-7", "12-20", "14-7", "14-10", "15-1", "16-16", "20-12", "20-19"]
N = 500                          # windows per card per day, as the DMS file
OFFSET, LENGTH = 1200, 256       # as data/wisig_dms_make.py: from sample 1200 on, back to back
EARLY = 8                        # each FFT window starts 8 samples into the 16-sample cyclic prefix (its middle)
END_MARGIN = 16                  # keep windows this many samples (25 MS/s) away from the end of the equalized part
RAW = "data/raw/wisig_raw"
SMS = "data/processed/wisig_16tx_500.npz"                    # where every kept packet starts and ends (s, f)
DMS = "data/processed/wisig_16tx_500_dms_consecutive.npz"    # the DMS file used so far, to compare the windows with
OUT = "data/processed/wisig_16tx_500_dms_consecutive_eqsym.npz"


def equalize_by_symbol(pkt, keep_freq=False):
    """pkt: complex, 25 MS/s, as cut by ws.split_signal. Returns (out, d): the packet with the channel taken out,
    25 MS/s, where out[i] holds the samples received at pkt[i + d]; or None when 4.2 finds no start.
    keep_freq=True also returns the equalized subcarriers of every symbol after the preamble (n_symbols, 52), with the
    frequency offset still out (only used to check the equalization)."""
    y = ws.to_20msps_padded(pkt)                                           # 4.1 (20 zeros in front, as WiSig)
    off = ws.packet_detect(y)                                              # 4.2
    if off is None or off < 1 or off + 800 > len(y):                       # the same checks as ws.equalize_from
        return None
    seg = y[off - 1:]                                                      # from the start to the end of the packet
    n = np.arange(1, len(seg) + 1)
    f1 = ws.coarse_cfo(seg[0:160])                                         # 4.3
    seg = seg * np.exp(-2j * np.pi * f1 * n / ws.FS_WLAN)
    f2 = ws.fine_cfo(seg[160:320])
    seg = seg * np.exp(-2j * np.pi * f2 * n / ws.FS_WLAN)
    demod = ws.lltf_demodulate(seg[160:320], early=EARLY)                  # 4.4
    nvar = ws.noise_estimate(demod)
    H = ws.lltf_channel_estimate(demod)
    W = np.conj(H) / (np.abs(H) ** 2 + nvar)                               # WiSig's MMSE weights, the 52 used ones

    # How many samples the start in 4.2 was off: the main tap of the weights (dividing by the channel undoes it).
    G = np.zeros(64, complex)
    G[ws.DAT] = W
    shift = 32 - int(np.argmax(np.abs(np.roll(np.fft.ifft(G), 32))))
    n_sym = (len(seg) - 320 - max(shift, 0)) // 80                         # whole symbols after the preamble
    z = np.zeros(320 + 80 * n_sym, complex)
    Y = np.fft.fft(seg[:320].reshape(5, 64), axis=1)[:, ws.DAT]            # the preamble: WiSig's own 4.5 (never in
    Z = np.zeros((5, 64), complex)                                         # a DMS window, kept so the packet is whole)
    Z[:, ws.DAT] = Y * W
    z[:320] = np.fft.ifft(Z, axis=1).reshape(-1)
    # Each FFT window starts EARLY samples before the symbol's own start (the start found in 4.2 moved by `shift`),
    # so it stays inside the 16-sample prefix; `turn` undoes the early start, and the shift is undone the same way.
    turn = np.exp(2j * np.pi * ws.SUBC * (EARLY - shift) / 64)
    freq = []
    for m in range(n_sym):
        s = 320 + 80 * m                                                   # where symbol m starts (its prefix)
        w0 = s + 16 - EARLY + shift                                        # prefix dropped
        Ys = np.fft.fft(seg[w0:w0 + 64])[ws.DAT] * turn
        Zs = np.zeros(64, complex)
        Zs[ws.DAT] = Ys * W                                                # DC and the band edges stay 0
        u = np.fft.ifft(Zs)
        z[s:s + 80] = np.concatenate([u[-16:], u])                         # prefix put back
        if keep_freq:
            freq.append(Zs[ws.DAT])
    z = z * np.exp(2j * np.pi * (f1 + f2) * np.arange(1, len(z) + 1) / ws.FS_WLAN)   # 4.6
    out = ws.resample_matlab(z, 5, 4)                                      # 4.7
    # Where out sits in pkt: y[i] is pkt at (i - 20) * 1.25, and seg starts at y[off - 1]. Dividing by the channel also
    # moves the packet by the few samples the start in 4.2 was off; the weights' main tap says by how many.
    d = (off - 21 + shift) * 1.25
    return (out, d, np.array(freq)) if keep_freq else (out, d)


def iq(windows):
    """List of complex windows -> float32 (N, 256, 2), I and Q last, as in the other files."""
    w = np.stack(windows)
    return np.stack([w.real, w.imag], axis=-1).astype(np.float32)


def build(transmitters=TX, days=DAYS, out_path=OUT):
    """Both versions of every window, for every card and day, into out_path, and a summary .csv next to it."""
    sms, dms = np.load(SMS), np.load(DMS)
    boxes, rows = {}, []
    for day in days:
        for tx, x in ws.read_recordings(RAW, day, transmitters):
            t0, key = time.time(), f"{tx}|{day}"
            s, f = sms[f"{key}|s"], sms[f"{key}|f"]
            raw, eq, used, starts, failed, short = [], [], [], [], 0, 0
            for j in range(len(s)):
                p = x[s[j] - 1:f[j]]                                       # kept packet j, cut as in ws.split_signal
                if len(p) < OFFSET + LENGTH:                               # too short for a data window, as the DMS file
                    short += 1
                    continue
                e = equalize_by_symbol(p)
                if e is None:                                              # 4.2 found no start: skipped
                    failed += 1
                    continue
                out, d = e
                for start in range(OFFSET, len(p) - LENGTH + 1, LENGTH):   # back to back, as the DMS file
                    i = int(round(start - d))                              # the same samples in the equalized packet
                    if i + LENGTH > len(out) - END_MARGIN:
                        break
                    assert i >= 500, "a DMS window reaches into the preamble"   # 400 samples at 20 MS/s = 500 at 25
                    raw.append(p[start:start + LENGTH])
                    eq.append(out[i:i + LENGTH])
                    used.append(j)
                    starts.append(start)
                    if len(raw) == N:
                        break
                if len(raw) == N:
                    break
            boxes[f"{key}|noneq"], boxes[f"{key}|eq"] = iq(raw), iq(eq)
            boxes[f"{key}|dms_packet"], boxes[f"{key}|dms_start"] = np.array(used), np.array(starts)
            same = bool(np.array_equal(used, dms[f"{key}|dms_packet"]) and np.array_equal(starts, dms[f"{key}|dms_start"])
                        and np.array_equal(boxes[f"{key}|noneq"], dms[f"{key}|noneq"]))
            rows.append(dict(tx=tx, day=day, windows=len(raw), packets_used=len(set(used)), start_not_found=failed,
                             too_short=short, same_windows_as_dms=same))
            print(f"{tx:6s} {day}: {len(raw)} windows from {len(set(used))} packets, {failed} start not found, "
                  f"{short} too short, same windows as the DMS file: {same}, {time.time() - t0:.0f} s", flush=True)
    np.savez(out_path, **boxes)
    summary = pd.DataFrame(rows)
    summary.to_csv(Path(out_path).with_suffix(".csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    build()
