"""ORACLE (KRI-16Devices-RawData) SMS windows. Every radio loops one identical 802.11a frame (9,600 samples at 5 MS/s),
so one signal = the first 256 samples of one frame: the preamble (the L-STF and the first 96 samples of the L-LTF),
found frame by frame. Two versions of the same frames:
  eq = equalized, as WiSig/ManySig (P1): coarse and fine frequency offset (from the L-STF / L-LTF) removed, channel
       from the L-LTF, MMSE on 5 blocks of 64 samples, frequency offset put back
  l2 = phase removed (P2): the frame turned by its own average channel phase (from its L-LTF); channel and frequency
       offset kept
Same layout as the other files: "<radio>|<run>|eq" and "<radio>|<run>|l2" -> float32 (n, 256, 2), I and Q;
"<radio>|<run>|s" = where each frame starts in the recording. A recording without real frames (median L-LTF match
below MIN_MATCH, or frames not every 9,600 samples) stops the build: 3123D58 at 2 ft, run 1, is noise only, so it is
left out of RADIOS.
load_oracle_sms gives the same output as load_wisig_sms: (signals, meta); "day" in meta is the run.

Build on its own, from the repo root (about a minute per distance):
    python -m data.oracle_sms
"""
from pathlib import Path

import numpy as np
import pandas as pd

RADIOS = ["3123D52", "3123D54", "3123D64", "3123D65", "3123D70", "3123D76", "3123D78", "3123D79",
          "3123D7B", "3123D7D", "3123D7E", "3123D80", "3123D89", "3123EFE", "3124E4A"]      # 16 minus 3123D58
RUNS = ["run1", "run2"]
FS = 5e6                                         # sample rate (Hz)
PERIOD = 9600                                    # samples per frame (the frame repeats with no gap)
MIN_MATCH = 0.7                                  # median L-LTF match (0..2) a recording needs: real 1.03-1.87 (2-62 ft), noise 0.39
MIN_REGULAR = 0.8                                # share of frame-to-frame steps of 9,600 +- 1 it needs: real 93-100%, noise 37%

# the 802.11a long training symbol: 52 used subcarriers (-26..26 without 0)
LTF_F = np.array([1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
                  1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1], float)
_X = np.zeros(64, complex)
_X[np.arange(-26, 27) % 64] = LTF_F
LTF_T = np.fft.ifft(_X) * 64 / np.sqrt(52)       # one long symbol in time, 64 samples
LTF_SEQ = LTF_F[LTF_F != 0]                      # its 52 values
DAT = np.r_[38:64, 1:27]                         # their FFT bins
SUBC = np.r_[-26:0, 1:27]                        # their subcarrier numbers


def ltf_score(x):
    """Match with the L-LTF at every position t (t = start of long symbol 1), both symbols: 0..2."""
    c = np.abs(np.correlate(x, LTF_T, mode="valid"))
    e = np.sqrt(np.convolve(np.abs(x) ** 2, np.ones(64), "valid")) * np.linalg.norm(LTF_T)
    r = c / (e + 1e-12)
    return r[:-64] + r[64:]


def best_start(y, lo, hi):
    """Frame start (first L-STF sample) in [lo, hi) with the best L-LTF match; long symbol 1 = start + 192."""
    a, b = lo + 192, hi + 192
    seg = y[a:b + 128 + 63]
    if len(seg) < 128 + 64:
        return None, 0.0
    sc = ltf_score(seg)[:b - a]
    j = int(np.argmax(sc))
    return lo + j, float(sc[j])


def smooth(starts, gap=3, min_len=10):
    """Between breaks (a step that differs from 9,600 by more than `gap`), frames follow a straight line (steady clock
    drift): fit start = a + b * k there and round, so noise can't move a start by +-1 sample at low SNR."""
    out = starts.copy()
    cut = np.flatnonzero(np.abs(np.diff(starts) - PERIOD) > gap) + 1
    for seg in np.split(np.arange(len(starts)), cut):
        if len(seg) >= min_len:
            b, a = np.polyfit(seg, starts[seg], 1)
            out[seg] = np.round(a + b * seg).astype(int)
    return out


def frame_starts(y, n_frames, search=6, keep=0.7):
    """Track frames one by one: next start = previous + 9,600 +- `search`. If the match drops below 60% of the recent
    level or sits at the edge (a break in the recording), search a whole period again. Then keep only frames whose
    match is >= `keep` x the recording's median (drops frames cut by a break). A third more frames than needed are
    tracked, so enough remain after that. Returns (starts, scores) of the first n_frames kept frames, and the
    recording's median match."""
    s, sc = best_start(y, 0, PERIOD)
    starts, scores = [s], [sc]
    while len(starts) < n_frames + n_frames // 3:
        p = starts[-1] + PERIOD
        if p + 400 > len(y):
            break
        s, sc = best_start(y, p - search, p + search + 1)
        if s is None or sc < 0.6 * np.median(scores[-50:]) or abs(s - p) == search:
            s, sc = best_start(y, starts[-1] + 400, starts[-1] + 400 + PERIOD)
            if s is None:
                break
        starts.append(s)
        scores.append(sc)
    starts, scores = smooth(np.array(starts)), np.array(scores)
    good = scores >= keep * np.median(scores)
    return starts[good][:n_frames], scores[good][:n_frames], float(np.median(scores))


def ltf_channel(seg):
    """seg: 320 samples from the frame start (L-STF + L-LTF). Coarse and fine frequency offset removed, then the LS
    channel per data subcarrier from the two long symbols. Returns (seg without the offset, offset in Hz, H, noise)."""
    n = np.arange(1, len(seg) + 1)
    f1 = float(np.angle(np.vdot(seg[0:144], seg[16:160])) * FS / (2 * np.pi * 16))      # coarse, L-STF
    seg = seg * np.exp(-2j * np.pi * f1 * n / FS)
    ltf = seg[160:320]
    f2 = float(np.angle(np.vdot(ltf[32:96], ltf[96:160])) * FS / (2 * np.pi * 64))       # fine, L-LTF
    seg = seg * np.exp(-2j * np.pi * f2 * n / FS)
    ltf = seg[160:320]
    early = 8                                                                            # FFT windows 8 samples into the guard
    s1, s2 = ltf[32 - early:96 - early], ltf[96 - early:160 - early]
    demod = np.fft.fft(np.stack([s1, s2], axis=1), axis=0)[DAT] * (np.sqrt(52) / 64)
    demod = demod * np.exp(2j * np.pi * SUBC * early / 64)[:, None]
    noise = float(np.mean(np.abs(demod[:, 0] - demod[:, 1]) ** 2) / 2)
    h = demod.mean(axis=1) / LTF_SEQ
    return seg, f1 + f2, h, noise


def equalized(seg):
    """P1: WiSig's equalization of the frame's first 320 samples, the first 256 returned."""
    seg, f, h, noise = ltf_channel(seg)
    y = np.fft.fft(seg[:320].reshape(5, 64), axis=1)[:, DAT]
    z = np.zeros((5, 64), complex)
    z[:, DAT] = y * np.conj(h) / (np.abs(h) ** 2 + noise)                                 # MMSE per subcarrier
    z = np.fft.ifft(z, axis=1).reshape(-1) * np.exp(2j * np.pi * f * np.arange(1, 321) / FS)   # offset back
    return z[:256]


def phase_removed(seg):
    """P2: the frame's first 256 samples as received, turned by its average channel phase (one angle per frame)."""
    _, _, h, _ = ltf_channel(seg)
    return seg[:256] * np.exp(-1j * np.angle(h.sum()))


def iq(z):
    return np.stack([z.real, z.imag], axis=-1).astype(np.float32)


def make_oracle_sms(root, out, radios, distance, n):
    """The first n frames of every radio and run at this distance, both versions -> one .npz."""
    boxes = {}
    for radio in radios:
        for run in RUNS:
            f = Path(root) / f"{distance}ft" / f"WiFi_air_X310_{radio}_{distance}ft_{run}.sigmf-data"
            y = np.memmap(f, dtype=np.complex128, mode="r")                 # complex128, although the metadata says cf32
            starts, scores, median = frame_starts(y, n)
            regular = float(np.mean(np.abs(np.diff(starts) - PERIOD) <= 1))
            if median < MIN_MATCH or regular < MIN_REGULAR:
                raise ValueError(f"{f.name}: median L-LTF match {median:.2f}, regular steps {regular:.0%}: no real frames")
            if len(starts) < n:
                raise ValueError(f"{f.name}: only {len(starts)} good frames, not {n}")
            segs = [np.asarray(y[s:s + 320]) for s in starts]
            boxes[f"{radio}|{run}|eq"] = np.stack([iq(equalized(seg)) for seg in segs])
            boxes[f"{radio}|{run}|l2"] = np.stack([iq(phase_removed(seg)) for seg in segs])
            boxes[f"{radio}|{run}|s"] = starts
            print(f"{distance} ft {radio} {run}: {n} frames, median L-LTF match {median:.2f}, regular steps {regular:.0%}",
                  flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **boxes)


def load_oracle_sms(radios, distance, n, version, path, raw_root):
    """Return (signals, meta), built first from the raw recordings if the .npz isn't there.
    version: "eq" (P1, equalized) or "l2" (P2, phase removed).
    signals: float32 (N, 256, 2), not normalized.   meta: tx (radio), rx, day (= run), idx (frame number)."""
    path = Path(path)
    if not path.exists():                                    # first run on this machine: build it
        make_oracle_sms(raw_root, path, radios, distance, n)

    blocks, rows = [], []
    with np.load(path) as ds:
        for radio in radios:
            for run in RUNS:
                block = ds[f"{radio}|{run}|{version}"]       # one box: (n, 256, 2)
                if len(block) != n:                          # built with other settings
                    raise ValueError(f"{radio}|{run} has {len(block)} frames, not {n}. Delete {path} to rebuild it.")
                blocks.append(block)
                rows += [(radio, "B210", run, i) for i in range(len(block))]

    signals = np.concatenate(blocks)                         # 15 radios x 2 runs x 990 -> (29 700, 256, 2)
    meta = pd.DataFrame(rows, columns=["tx", "rx", "day", "idx"])
    return signals, meta


if __name__ == "__main__":
    for d in (2, 32, 62):
        make_oracle_sms("data/raw/oracle/KRI-16Devices-RawData", f"data/processed/oracle_sms_{d}ft_990.npz",
                        RADIOS, distance=d, n=990)