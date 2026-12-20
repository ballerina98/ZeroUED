"""ORACLE DMS slices with the channel taken out, receiver style: every OFDM symbol of every frame on its own.

The same slices as data/processed/oracle_<d>ft_1000_dms.npz (consecutive 256-sample slices from the start of each
recording, as the first submission cut them), kept twice:
    noneq = as received (the DMS file used so far)
    eq    = the same samples after every frame was equalized symbol by symbol:
              frame starts as for SMS (oracle_sms.frame_starts, then a straight line through them, as the clock drifts
              steadily), then for every frame: frequency offset, channel and noise from its own L-STF / L-LTF
              (oracle_sms.ltf_channel); the preamble equalized as WiSig (5 blocks of 64); the SIGNAL field and the 115
              data symbols one by one: drop the 16-sample prefix, FFT, WiSig's MMSE weights on the 52 used
              subcarriers (DC and the band edges 0), inverse FFT, prefix back; frequency offset back in.
            The part of the recording before the first whole frame uses the next frame's offset and channel (the
            same radio and room, 1.92 ms later). Slices that reach into samples no whole symbol covers (only at the
            very start of a recording) are skipped and the next slices are used, so a few slices differ from the
            DMS file. No pilot phase tracking (it would take out the slow phase drift of the radio's oscillator).
From the repo root:   python -m data.oracle_dms_eq_make
Writes data/processed/oracle_<d>ft_1000_dms_eqsym.npz for d = 2, 32, 62, in the layout of the DMS file:
"<radio>|<run>|noneq" and "<radio>|<run>|eq" -> float32 (1000, 256, 2), "<radio>|<run>|slice" = slice numbers.
"""
from pathlib import Path

import numpy as np

from data import oracle_sms as osms

RADIOS = osms.RADIOS                   # the 15 radios of the SMS file (3123D58 left out: 2 ft run 1 is noise only)
RUNS = osms.RUNS
DISTANCES = (2, 32, 62)
N, LENGTH = 1000, 256                  # slices per radio and run, samples per slice, as the DMS file
PERIOD, FS = osms.PERIOD, osms.FS      # 9,600 samples per frame, 5 MS/s
EARLY = 8                              # each FFT window starts 8 samples into the 16-sample prefix (its middle)
ROOT = "data/raw/oracle/KRI-16Devices-RawData"
OUT = "data/processed/oracle_{d}ft_1000_dms_eqsym.npz"


def frame_grid(y, n_frames):
    """Starts of frames -1, 0, 1, ..., n_frames - 1: a straight line through the starts oracle_sms finds (the frames
    repeat every 9,600 samples, with a steady clock drift). Frame -1 is the partial one before the first whole frame."""
    starts, _, _ = osms.frame_starts(y, n_frames)
    k = np.round((starts - starts[0]) / PERIOD).astype(int)
    b, a = np.polyfit(k, starts, 1)
    return np.round(a + b * np.arange(-1, n_frames)).astype(int)


def equalize_frame(frame, est=None):
    """frame: the 9,600 samples of one frame (complex), from its first L-STF sample. est: (offset, H, noise) to use
    instead of the frame's own (for the partial frame -1). Returns (z, shift, est): the frame with the channel taken
    out on the 4.2 grid, how many samples the content is ahead of that grid (z[i] holds what was received at
    frame[i + shift]), and the estimates used. Samples whose symbol isn't whole in `frame` are NaN."""
    n = np.arange(1, PERIOD + 1)
    if est is None:
        _, f, h, noise = osms.ltf_channel(frame[:320])             # offset (Hz), channel, noise from this frame
        est = (f, h, noise)
    f, h, noise = est
    seg = frame * np.exp(-2j * np.pi * f * n / FS)                 # offset out, n counted from the frame start
    W = np.conj(h) / (np.abs(h) ** 2 + noise)                      # WiSig's MMSE weights, the 52 used subcarriers
    G = np.zeros(64, complex)
    G[osms.DAT] = W
    shift = 32 - int(np.argmax(np.abs(np.roll(np.fft.ifft(G), 32))))
    z = np.full(PERIOD, np.nan, complex)
    if np.isfinite(seg[:320]).all():                               # the preamble: WiSig's own 5 blocks of 64
        Y = np.fft.fft(seg[:320].reshape(5, 64), axis=1)[:, osms.DAT]
        Z = np.zeros((5, 64), complex)
        Z[:, osms.DAT] = Y * W
        z[:320] = np.fft.ifft(Z, axis=1).reshape(-1)
    turn = np.exp(2j * np.pi * osms.SUBC * (EARLY - shift) / 64)   # undo the early start and the shift
    for m in range((PERIOD - 320) // 80):                          # the SIGNAL field and the 115 data symbols
        s = 320 + 80 * m
        w0 = s + 16 - EARLY + shift                                # prefix dropped
        if w0 < 0 or w0 + 64 > PERIOD or not np.isfinite(seg[w0:w0 + 64]).all():
            continue
        Zs = np.zeros(64, complex)
        Zs[osms.DAT] = np.fft.fft(seg[w0:w0 + 64])[osms.DAT] * turn * W
        u = np.fft.ifft(Zs)
        z[s:s + 80] = np.concatenate([u[-16:], u])                 # prefix put back
    z = z * np.exp(2j * np.pi * f * n / FS)                        # offset back in
    return z, shift, est


def equalize_recording(y, n_samples):
    """The first n_samples of a recording with the channel taken out, frame by frame; NaN where no whole symbol."""
    grid = frame_grid(y, n_samples // PERIOD + 3)
    out = np.full(n_samples, np.nan, complex)
    frames = {}
    for k, st in enumerate(grid[1:]):                              # whole frames first: 0, 1, 2, ...
        if st >= n_samples:
            break
        frames[k] = equalize_frame(np.asarray(y[st:st + PERIOD]))
    st = grid[0]                                                   # frame -1: the samples before frame 0
    part = np.full(PERIOD, np.nan, complex)
    part[max(0, -st):] = np.asarray(y[max(0, st):st + PERIOD])
    frames[-1] = equalize_frame(part, est=frames[0][2])
    shifts = []
    for k, (z, shift, _) in sorted(frames.items()):
        st = grid[k + 1] + shift                                   # where the content sits in the recording
        lo, hi = max(0, st), min(n_samples, st + PERIOD)
        if hi > lo:
            piece = z[lo - st:hi - st]
            keep = np.isfinite(piece)
            out[lo:hi][keep] = piece[keep]
        shifts.append(shift)
    return out, shifts


def build(distances=DISTANCES, radios=RADIOS, runs=RUNS, out=OUT, root=ROOT):
    for d in distances:
        boxes = {}
        for radio in radios:
            for run in runs:
                f = Path(root) / f"{d}ft" / f"WiFi_air_X310_{radio}_{d}ft_{run}.sigmf-data"
                y = np.memmap(f, dtype=np.complex128, mode="r")    # complex128, although the metadata says cf32
                n_samples = (N + 40) * LENGTH                      # room for the few skipped slices
                eq, shifts = equalize_recording(y, n_samples)
                raw = np.asarray(y[:n_samples])
                keep = [i for i in range(n_samples // LENGTH) if np.isfinite(eq[i * LENGTH:(i + 1) * LENGTH]).all()][:N]
                if len(keep) < N:
                    raise ValueError(f"{f.name}: only {len(keep)} whole slices")
                idx = np.array(keep)
                iq = lambda x: np.stack([x.real, x.imag], axis=-1).astype(np.float32)
                boxes[f"{radio}|{run}|noneq"] = iq(np.stack([raw[i * LENGTH:(i + 1) * LENGTH] for i in idx]))
                boxes[f"{radio}|{run}|eq"] = iq(np.stack([eq[i * LENGTH:(i + 1) * LENGTH] for i in idx]))
                boxes[f"{radio}|{run}|slice"] = idx
                print(f"{d} ft {radio} {run}: {N} slices, first {idx[0]}, last {idx[-1]}, "
                      f"skipped {idx[-1] + 1 - N}, shifts {sorted(set(shifts))}", flush=True)
        path = Path(out.format(d=d))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **boxes)


if __name__ == "__main__":
    build()
