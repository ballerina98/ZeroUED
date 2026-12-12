"""WiSig raw SMS -> ManySig-like signals, step by step, in Python.

Step numbers are the ones in "wisig to manysig preprocessing pipeline (typed).pdf":
    1    find bursts                      (WiSig: split.m, find_beg.m)
    2    trim each burst                  (WiSig: myVAD.m)
    3    keep a burst as a packet, 3.1-3.5 (WiSig: split_signal_fun.m, signal_energy.m, pair_length.m)
    4    NON-EQ: first 256 samples        (WiSig: build_dataset_multirx.py)
    4    EQ: 4.1-4.7                      (WiSig: equalize_channel.m)
    5    drop transmitters with <= 3 packets

Steps 1-3 and 4 NON-EQ copy WiSig's MATLAB code line by line, including its quirks
(signed thresholds, 2-sample voice-detector frames, the one-sample shift in "s = s + st").
MATLAB counts from 1; the variables that hold MATLAB positions say so in their comment.

4 EQ copies equalize_channel.m. Its MATLAB WLAN Toolbox calls (not installed here) are replaced by
the usual estimators: L-STF delay-and-correlate detection (built the way wlanPacketDetect works,
block by block), CFO from the phase of the L-STF / L-LTF repeats, channel = the two L-LTF symbols
divided by their known values, noise from their difference. MATLAB's `resample` is copied with
its default filter. Results close to 0.999999 (median similarity).
"""

import re
import tarfile
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import firls, upfirdn
from scipy.signal.windows import kaiser

FS_RAW = 25e6         # raw WiSig sample rate
FS_WLAN = 20e6        # 802.11a/g sample rate used inside 4 EQ


# --------------------------------------------------------------------------------------------
# Reading the raw recordings
# --------------------------------------------------------------------------------------------

# Which k.tar holds each transmitter (receiver 1-1; the same on every day). From the census of
# your 22 tars. Days 03_01, 03_08, 03_15 have tars 3, 4, 5, 6, 9; 03_23 also has 1 and 2.
TAR_OF = {
    "1-1": 1, "1-10": 1, "1-11": 1, "1-12": 1, "1-14": 1, "1-15": 1, "1-16": 1, "1-18": 1, "1-19": 1,
    "1-2": 1, "1-20": 1, "1-8": 1, "1-9": 1, "2-1": 1, "2-2": 1, "2-3": 1, "2-4": 1, "2-5": 1, "2-6": 1,
    "2-7": 1, "2-12": 2, "2-13": 2, "2-14": 2, "2-15": 2, "2-16": 2, "2-17": 2, "2-18": 2, "2-19": 2,
    "2-20": 2, "2-8": 2, "3-1": 2, "3-13": 2, "3-18": 2, "3-19": 2, "3-2": 2, "3-20": 2, "3-3": 2,
    "3-8": 2, "4-1": 2, "4-10": 2, "4-11": 3, "5-1": 3, "5-16": 3, "5-20": 3, "5-5": 3, "6-1": 3,
    "6-15": 3, "6-20": 3, "6-6": 3, "7-1": 3, "7-10": 3, "7-11": 3, "7-12": 3, "7-13": 3, "7-14": 3,
    "7-20": 3, "7-7": 3, "7-8": 3, "7-9": 3, "8-1": 3, "8-13": 4, "8-14": 4, "8-18": 4, "8-20": 4,
    "8-3": 4, "8-7": 4, "8-8": 4, "9-1": 4, "9-14": 4, "9-20": 4, "9-7": 4, "10-1": 4, "10-10": 4,
    "10-11": 4, "10-17": 4, "10-20": 4, "10-4": 4, "10-7": 4, "11-1": 4, "11-4": 4, "11-10": 5,
    "11-11": 5, "11-14": 5, "11-17": 5, "11-19": 5, "11-20": 5, "11-7": 5, "12-1": 5, "12-19": 5,
    "12-20": 5, "12-7": 5, "13-14": 5, "13-18": 5, "13-19": 5, "13-20": 5, "13-3": 5, "13-7": 5,
    "13-8": 5, "14-7": 5, "14-8": 5, "14-10": 6, "14-11": 6, "14-12": 6, "14-13": 6, "14-14": 6,
    "14-19": 6, "14-20": 6, "14-9": 6, "15-1": 6, "15-15": 6, "15-19": 6, "15-6": 6, "16-1": 6,
    "16-16": 6, "16-19": 6, "16-20": 6, "16-5": 6, "17-10": 6, "17-11": 6, "17-3": 6, "20-10": 9,
    "20-11": 9, "20-12": 9, "20-14": 9, "20-15": 9, "20-16": 9, "20-17": 9, "20-18": 9, "20-19": 9,
    "20-20": 9, "20-5": 9, "20-6": 9, "20-7": 9, "20-8": 9,
}


def read_recordings(root, day, transmitters):
    """Yield (tx, x) for each wanted transmitter of one day, receiver 1-1.

    root: the folder that holds wifi_<day>/<k>.tar (in your repo: data/raw/wisig_raw).
    x:    complex64 array, the whole 0.512 s recording (12.8 M samples), as stored in the .dat
          (float32 I, float32 Q, interleaved; WiSig reads it with read_complex_binary.m).
    Only the tars that hold the wanted transmitters are opened; each tar is read once.
    """
    wanted = set(transmitters)
    for k in sorted({TAR_OF[tx] for tx in wanted}):
        left = {tx for tx in wanted if TAR_OF[tx] == k}
        with tarfile.open(Path(root) / f"wifi_{day}" / f"{k}.tar", "r|gz") as tf:   # gzip, despite .tar
            for m in tf:
                g = re.search(r"(\d+-\d+):*\}_rx", m.name)
                if g and g.group(1) in left:
                    yield g.group(1), np.frombuffer(tf.extractfile(m).read(), dtype=np.complex64)
                    left.discard(g.group(1))
                    if not left:
                        break


# --------------------------------------------------------------------------------------------
# Step 1: find bursts (find_beg.m, split.m)
# --------------------------------------------------------------------------------------------

def _quiet_count(re_x, im_x, thr):
    """cq[i] = how many of the first i samples are 'quiet' (I < thr AND Q < thr), so a MATLAB
    range x(a:b) holds cq[b] - cq[a-1] quiet samples. The test is signed, as in WiSig's code:
    a sample with large NEGATIVE I and Q counts as quiet."""
    quiet = (re_x < thr) & (im_x < thr)
    cq = np.zeros(len(re_x) + 1, np.int64)
    np.cumsum(quiet, out=cq[1:])
    return cq


def find_beg(re_x, im_x, thr=0.005, n=100):
    """find_beg.m with start = 1: the middle of the first 100-sample block where every sample is
    quiet (threshold 0.005), plus 1. Returns a MATLAB position.
    The first block is x(1:101) (it needs >= 100 quiet of its 101); the next ones are x(102:201), ..."""
    L = len(re_x)
    cq = _quiet_count(re_x, im_x, thr)
    k = np.arange(1, (L - 1) // n + 2)
    j = 1 + n * k                                    # block ends (MATLAB positions)
    jprev = np.concatenate([[0], j[:-1]])
    ok = (j <= L) & (cq[np.minimum(j, L)] - cq[np.minimum(jprev, L)] >= n)
    if not ok.any():
        raise ValueError("find_beg: no quiet block (MATLAB would stop with an error here)")
    return int(j[np.argmax(ok)] - n // 2 + 1)        # e = max((j+j-n)/2, 0) + start


def split(loud, cq, L, start, n=100):
    """split.m: one burst after MATLAB position `start`.

    s = the first loud sample (I > 0.01 OR Q > 0.01, signed) after `start`, minus 50.
    e = the middle of the first 100-sample block, counted from that loud sample, with no loud
        sample in it (block 1 = x(i:i+100), then x(i+101:i+200), ...).
    loud: sorted MATLAB positions of loud samples; cq: quiet counts for threshold 0.01.
    Returns (s, e) as MATLAB positions, -1 when not found.
    """
    p = np.searchsorted(loud, start + 1)
    if p == len(loud):
        return -1, -1
    i = int(loud[p])
    s = i - n // 2
    k0 = 1
    while True:
        k = np.arange(k0, k0 + 4096)
        j = i + n * k
        jprev = np.where(k == 1, i - 1, i + n * (k - 1))
        if jprev[0] >= L:
            return s, -1
        ok = (j <= L) & (cq[np.minimum(j, L)] - cq[np.minimum(jprev, L)] >= n)
        if ok.any():
            return s, int(j[np.argmax(ok)] - n // 2)
        k0 += len(k)


# --------------------------------------------------------------------------------------------
# Step 2: trim each burst (myVAD.m: Rabiner & Sambur's speech voice activity detector)
# --------------------------------------------------------------------------------------------

def my_vad(y, Ts=1e-7, Tsh=1e-7, Fs=FS_RAW, Ini=2e-6, ZTh=40):
    """myVAD.m on y = the I part of one burst. Returns (x_start, x_finish), MATLAB positions in y.

    Frames are fix(Ts*Fs) = 2 samples long, shifted by 2; the first fix((Ini-Ts)/Tsh)+1 = 20
    frames (40 samples) are the noise reference. Energy per frame = sum |y .* hamming(2)|;
    zero-crossing rate per frame = 1 if the two samples have different signs (>= 0 vs < 0).
    """
    w = int(np.fix(Ts * Fs))
    o = int(np.fix(Tsh * Fs))
    L = len(y)
    segs = int(np.fix((L - w) / o)) + 1
    sil = int(np.fix((Ini - Ts) / Tsh)) + 1
    win = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(w) / (w - 1))      # hamming(w), symmetric
    frames = y[(np.arange(segs) * o)[:, None] + np.arange(w)]
    nonneg = frames >= 0
    zcr = (nonneg[:, 1:] != nonneg[:, :-1]).sum(axis=1)
    erg = np.abs(frames * win).sum(axis=1)

    IMN = erg[:sil].mean()                 # noise energy
    IMX = erg.max()
    ITL = min(0.03 * (IMX - IMN) + IMN, 4 * IMN)
    ITU = 5 * ITL
    IZCT = min(ZTh, zcr[:sil].mean() + 2 * zcr[:sil].std(ddof=1))

    # start: first frame above ITU, then back to the last frame below ITL, plus one
    above = np.flatnonzero(erg > ITU)
    ITUs = above[0] + 1 if above.size else 0                       # MATLAB frame number, 0 = none
    below = np.flatnonzero(erg[:ITUs] < ITL)
    start = below[-1] + 2 if below.size else 1
    # finish: the same from the other end
    ergf = erg[::-1]
    abovef = np.flatnonzero(ergf > ITU)
    ITUf = abovef[0] + 1 if abovef.size else 0
    belowf = np.flatnonzero(ergf[:ITUf] < ITL)
    finish = segs - (belowf[-1] + 1 if belowf.size else 0) + 1

    # zero-crossing refinement: up to 25 frames before start / after finish
    back = min(start, 25)
    ms = np.arange(start, start - back, -1)
    hit = ms[zcr[ms - 1] > IZCT]
    if hit.size > 3:
        start = int(hit[-1])
    fwd = min(segs - finish, 25)
    if fwd > 0:
        ns = np.arange(finish + 1, finish + fwd + 1)
        hitf = ns[zcr[ns - 1] > IZCT]
        if hitf.size > 3:
            finish = int(hitf[-1])
    if finish < 2:
        raise ValueError("my_vad: finish < 2 (MATLAB would stop with an error here)")
    return int((start - 1) * o + 1), int((finish - 2) * o + 1)       # FrmIndex(start), FrmIndex(finish-1)


# --------------------------------------------------------------------------------------------
# Steps 1-3 together (split_signal_fun.m)
# --------------------------------------------------------------------------------------------

def split_signal(x):
    """split_signal_fun.m for one recording. Returns (packets, table).

    packets: list of complex64 arrays, x(s:f) of every kept burst, in time order (WiSig's packet_log).
    table:   dict of numpy arrays, one entry per burst found (kept or not): s, f (MATLAB positions,
             after WiSig's s = s + st), length (f - s + 1 from the voice detector), energy (mean |I|),
             peak (max |I|), z (z-score of length), kept (True/False).
    """
    L = len(x)
    re_x = x.real.astype(np.float64)
    im_x = x.imag.astype(np.float64)

    en = find_beg(re_x, im_x)                                   # skip the quiet start
    final = L - find_beg(re_x[::-1], im_x[::-1])                # ... and the quiet end
    loud = np.flatnonzero((re_x > 0.01) | (im_x > 0.01)) + 1    # MATLAB positions
    cq = _quiet_count(re_x, im_x, 0.01)

    S, F, LEN, ENERGY, PEAK = [], [], [], [], []
    while en < final:
        st, en = split(loud, cq, L, en)                         # 1: next burst
        if en >= final or en == -1 or st == -1:
            break
        y = re_x[st - 1:en]                                     # x_r(st:en): I only
        s, f = my_vad(y)                                        # 2: trim
        LEN.append(f - s + 1)
        seg = y[s - 1:f]                                        # y(s:f)
        ENERGY.append(np.abs(seg).mean())                       # signal_energy.m on I: mean |I|
        PEAK.append(np.abs(seg).max())                          #                       max |I|
        S.append(s + st)                                        # WiSig: s = s + st (one sample late)
        F.append(f + st)

    S, F = np.array(S), np.array(F)
    LEN, ENERGY, PEAK = np.array(LEN), np.array(ENERGY), np.array(PEAK)
    z = (LEN - LEN.mean()) / LEN.std(ddof=1)
    span = F - S                                                # pair_length.m: f - s
    nxt = np.concatenate([span[1:], [0]])
    common = (np.abs(z) < 5) & (PEAK < 0.5) & (ENERGY < 0.25) & (ENERGY > 0.001)   # 3.5, 3.3, 3.4
    kept = common & (span >= 1000) & (nxt <= 2000)              # 3.1, 3.2
    if len(S):
        kept[-1] = common[-1] & (span[-1] >= 1000)              # the last burst has no next burst
    packets = [x[s - 1:f].copy() for s, f in zip(S[kept], F[kept])]    # x(s:f)
    table = dict(s=S, f=F, length=LEN, energy=ENERGY, peak=PEAK, z=z, kept=kept)
    return packets, table


# --------------------------------------------------------------------------------------------
# Step 4 NON-EQ (build_dataset_multirx.py: slc = slice(0, 256))
# --------------------------------------------------------------------------------------------

def non_equalized(pkt, n=256):
    """The first 256 samples of the packet, as (256, 2) float32: column 0 = I, column 1 = Q."""
    w = pkt[:n]
    return np.stack([w.real, w.imag], axis=-1).astype(np.float32)


# --------------------------------------------------------------------------------------------
# Step 4 EQ (equalize_channel.m)
# --------------------------------------------------------------------------------------------

def resample_matlab(x, p, q, N=10, beta=5.0):
    """MATLAB's resample(x, p, q) with its default filter: firls low-pass of length 2*N*max(p,q)+1,
    times a Kaiser window (beta 5), scaled to gain p; then upfirdn and MATLAB's delay removal.
    Output length ceil(len(x)*p/q)."""
    g = gcd(p, q)
    p, q = p // g, q // g
    pqmax = max(p, q)
    fc = 1 / 2 / pqmax
    L = 2 * N * pqmax + 1
    h = firls(L, [0, 2 * fc, 2 * fc, 1], [1, 1, 0, 0]) * kaiser(L, beta)
    h = p * h / h.sum()
    Lhalf = (L - 1) / 2
    Lx = len(x)
    nz = int(np.floor(q - np.mod(Lhalf, q)))           # so that down-sampling hits the centre tap
    h = np.concatenate([np.zeros(nz), h])
    Lhalf += nz
    delay = int(np.floor(np.ceil(Lhalf) / q))
    nz1 = 0
    while np.ceil(((Lx - 1) * p + len(h) + nz1) / q) - delay < np.ceil(Lx * p / q):
        nz1 += 1
    h = np.concatenate([h, np.zeros(nz1)])
    y = upfirdn(h, x, up=p, down=q)
    Ly = int(np.ceil(Lx * p / q))
    return y[delay:delay + Ly]


def packet_detect(y, threshold=0.5, L=16):
    """Stand-in for wlanPacketDetect(y, 'CBW20'): the L-STF delay-and-correlate test, block by block.

    The short training field repeats every L = 16 samples (at 20 MS/s), so inside it a sample
    matches the sample 16 later. The signal is read in blocks of 160 samples (one L-STF), each
    block starting 80 samples after the previous one. In a block, for 80 window positions m:
        C[m] = sum over 16 samples of conj(y[m+k+16]) y[m+k]                  (k = 0..15)
        P[m] = sum over 16 samples of (|y[m+k+16]|^2 + |y[m+k]|^2) / 2
        M[m] = |C[m] / 16|^2 / (P[m] / 16)^2                                  (about 1 in the L-STF)
    The first block where at least 1.5 x 16 = 24 of the 80 positions have M > threshold is the
    packet; the start (0-based offset) is the first such position. None if no block qualifies.

    Checked against WiSig's output: on 560 equalized ManySig signals (14-10 03-01, 20-19 03-15,
    6-15 03-23, 8-20 03-08) this returns exactly the start WiSig's MATLAB code used, every time.
    """
    lenLSTF, half = 10 * L, 5 * L
    ones = np.ones(L)
    n = 0
    while n * half + lenLSTF <= len(y):
        buf = y[n * half:n * half + lenLSTF]
        rxd, rx = buf[L:], buf[:-L]                                   # delayed and actual samples
        C = np.convolve(np.conj(rxd) * rx, ones)[L - 1:half + L - 1] / L
        P = np.convolve((np.abs(rxd) ** 2 + np.abs(rx) ** 2) / 2, ones)[L - 1:half + L - 1] / L
        M = np.abs(C) ** 2 / (P + np.finfo(float).eps) ** 2
        above = M > threshold
        if above.sum() >= 1.5 * L:
            return int(np.flatnonzero(above)[0]) + n * half
        n += 1
    return None


def coarse_cfo(stf, fs=FS_WLAN):
    """Stand-in for wlanCoarseCFOEstimate: angle of the L-STF matched with itself 16 samples later."""
    return float(np.angle(np.vdot(stf[:-16], stf[16:])) * fs / (2 * np.pi * 16))


def fine_cfo(ltf, fs=FS_WLAN):
    """Stand-in for wlanFineCFOEstimate: angle of long symbol 1 matched with long symbol 2 (64 later)."""
    return float(np.angle(np.vdot(ltf[32:96], ltf[96:160])) * fs / (2 * np.pi * 64))


# 802.11 L-LTF values on subcarriers -26..-1, +1..+26, and their FFT bins (MATLAB datIndx = [39:64 2:27])
LTF_SEQ = np.array([1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1,
                    1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1],
                   dtype=float)
DAT = np.r_[38:64, 1:27]


SUBC = np.r_[-26:0, 1:27]                           # subcarrier numbers in DAT order


def lltf_demodulate(ltf, early=8, scale=np.sqrt(52) / 64):
    """Stand-in for wlanLLTFDemodulate: FFT of the two long symbols, the 52 used subcarriers,
    scaled like WLAN Toolbox's OFDM demodulator. Shape (52, 2).

    Each 64-sample FFT window starts `early` samples before its long symbol, inside the guard
    (early = 8 is 0.75 of the way into the 32-sample L-LTF guard). Starting early turns
    subcarrier k by exp(-j 2 pi k early / 64), which is turned back here. Tested against ManySig:
    early = 8 matches best (0, 4, 6, 7, 9, 10, 12, 16 are all worse; see README)."""
    s1 = ltf[32 - early:96 - early]
    s2 = ltf[96 - early:160 - early]
    demod = np.fft.fft(np.stack([s1, s2], axis=1), axis=0)[DAT] * scale
    return demod * np.exp(2j * np.pi * SUBC * early / 64)[:, None]


def lltf_channel_estimate(demod):
    """Stand-in for wlanLLTFChannelEstimate: average of the two symbols divided by the known values."""
    return demod.mean(axis=1) / LTF_SEQ


def noise_estimate(demod):
    """Stand-in for helperNoiseEstimate: the two long symbols are the same, so their difference
    is noise only; variance per subcarrier = mean |d1 - d2|^2 / 2."""
    return float(np.mean(np.abs(demod[:, 0] - demod[:, 1]) ** 2) / 2)


def equalize_packet(pkt, start_shift=0, timing="detect", threshold=0.5):
    """equalize_channel.m for one packet (complex, 25 MS/s). Returns (256, 2) float32 or None.

    4.1 resample 25 -> 20 MS/s, then put 20 zeros in front
    4.2 find the packet start; keep 801 samples (WiSig uses the returned offset as a MATLAB
        index, so the 801 samples start one sample before the detected start)
    4.3 coarse CFO from the L-STF, remove it; fine CFO from the L-LTF, remove it
    4.4 channel and noise from the L-LTF
    4.5 MMSE-equalize the L-STF + L-LTF (320 samples) as 5 blocks of 64: FFT, keep the 52 used
        subcarriers, Y conj(H) / (|H|^2 + noise), all other bins 0, IFFT
    4.6 put the total CFO back (from n = 1, as in MATLAB)
    4.7 resample 20 -> 25 MS/s (400 samples) and keep the first 256

    timing="detect": the start comes from packet_detect (as WiSig: detection only).
    timing="fine":   the start comes from the L-LTF (usual receiver practice, see fine_start).
    start_shift moves the start by that many 20 MS/s samples (for testing).
    """
    y = to_20msps_padded(pkt)                                              # 4.1
    off = packet_detect(y, threshold) if timing == "detect" else fine_start(y)   # 4.2
    if off is None:
        return None
    return equalize_from(y, off + start_shift)


def to_20msps_padded(pkt):
    """4.1: resample(pkt, 4, 5), then 20 zeros in front (equalize_channel.m lines 4-5)."""
    y = resample_matlab(pkt.astype(np.complex128), 4, 5)
    return np.concatenate([np.zeros(20, complex), y])


def equalize_from(y, off):
    """4.2 (cut) to 4.7, given the detector's output `off` (wlanPacketDetect's return value).
    WiSig cuts pkt(strt_indx:strt_indx+800) with MATLAB indexing, i.e. y[off-1 : off+800] here."""
    if off < 1 or off + 800 > len(y):                                      # MATLAB: strt_indx+800 > length(pkt)
        return None
    seg = y[off - 1:off + 800]                                             # pkt(strt_indx:strt_indx+800)
    n = np.arange(1, len(seg) + 1)
    f1 = coarse_cfo(seg[0:160])                                            # 4.3a
    seg = seg * np.exp(-2j * np.pi * f1 * n / FS_WLAN)
    f2 = fine_cfo(seg[160:320])                                            # 4.3b
    seg = seg * np.exp(-2j * np.pi * f2 * n / FS_WLAN)
    demod = lltf_demodulate(seg[160:320])                                  # 4.4
    nvar = noise_estimate(demod)
    H = lltf_channel_estimate(demod)
    Y = np.fft.fft(seg[:320].reshape(5, 64), axis=1)[:, DAT]               # 4.5
    Z = np.zeros((5, 64), complex)
    Z[:, DAT] = Y * np.conj(H) / (np.abs(H) ** 2 + nvar)
    z = np.fft.ifft(Z, axis=1).reshape(-1)
    z = z * np.exp(2j * np.pi * (f1 + f2) * np.arange(1, 321) / FS_WLAN)   # 4.6
    out = resample_matlab(z, 5, 4)[:256]                                   # 4.7
    return np.stack([out.real, out.imag], axis=-1).astype(np.float32)

def aligned_raw(pkt, threshold=0.5):
    """The EQ path without 4.3-4.6 (no frequency offset, no channel): the same detected start (4.1-4.2) and the same
    20 -> 25 MS/s resampling (4.7), on the L-STF + L-LTF as received. Returns (256, 2) float32, or None in exactly
    the cases where equalize_packet returns None, so both keep the same packets."""
    y = to_20msps_padded(pkt)                                              # 4.1
    off = packet_detect(y, threshold)                                      # 4.2
    if off is None or off < 1 or off + 800 > len(y):                       # the same checks as equalize_packet
        return None
    out = resample_matlab(y[off - 1:off - 1 + 320], 5, 4)[:256]            # 4.7 on the 320 samples as received
    return np.stack([out.real, out.imag], axis=-1).astype(np.float32)


def fine_start(y, search=400):
    """Usual receiver timing (like wlanSymbolTimingEstimate): find the two long training symbols by
    matching the known long symbol; the packet starts 192 samples (160 L-STF + 32 guard) before
    the first one. Returns the 0-based start offset in y, or None."""
    seg = y[:search + 160 + 192]
    c = np.abs(np.correlate(seg, LTF64, "valid"))
    if len(c) <= 64:
        return None
    pair = c[:-64] + c[64:]                         # both long symbols together
    t = int(np.argmax(pair))
    return t - 192 if t >= 192 else None


_X = np.zeros(64, complex)
_X[DAT] = LTF_SEQ
LTF64 = np.fft.ifft(_X)                             # one long training symbol at 20 MS/s
