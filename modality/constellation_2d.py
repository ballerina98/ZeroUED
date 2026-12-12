"""2D constellation modality (paper Eq. 10-11): each signal becomes a picture of where its I/Q points land. Never sees labels."""
### WHY - in DMS the message changes every packet; the picture forgets WHEN each point came, keeps WHERE it landed
#   so the message (mostly) disappears, and shape distortions of the device (IQ imbalance, DC offset) stay
#   on OFDM it also loses rotation-type cues (frequency offset, phase noise) - see 2d_constellation_explained.html

import numpy as np

def constellation_2d(signals, bins, scale=None):
    # Turn loaded signals into pictures
    # signals: float32 array (n_signals, 256, 2) from a loader (I and Q last)
    # bins: grid size K, the picture is K x K (paper: 60)
    # scale: None = each signal by its own largest |value| (Eq. 10); a number = every signal divided by it
    #        (one number fitted on the FIT signals of the fold)
    # returns: float32 array (n_signals, 1, K, K); 1 = one channel (like a grayscale image); each picture sums to 1
    n_signals, n_points, _ = signals.shape                    # 24000 signals, 256 points each

    # 1. scale -> every point inside [-1, 1]
    if scale is None:                                         # each signal by its own largest |value| over I and Q (Eq. 10)
        peak = np.abs(signals).max(axis=(1, 2), keepdims=True)    # one number per signal, shape (n_signals, 1, 1)
        assert (peak > 0).all()                                   # an all-zero signal would divide by 0
        scaled = signals / peak
    else:                                                     # one number for all; louder than FIT -> the edge cells
        scaled = np.clip(signals / scale, -1, 1)

    images = np.zeros((n_signals, 1, bins, bins), dtype=np.float32)
    for n in range(n_signals):                                # one signal at a time, nothing mixed between signals
        # 2. count: how many of this signal's 256 points fall in each cell of the grid (Eq. 11)
        counts, _, _ = np.histogram2d(scaled[n, :, 0], scaled[n, :, 1],
                                      bins=bins, range=[[-1, 1], [-1, 1]])
        # 3. divide by the points of THIS signal (256), NOT by the number of signals
        images[n, 0] = counts / n_points
    return images


if __name__ == "__main__":
    # Quick check on v0/v1 data: shape, every picture sums to 1, how empty the pictures are, and a look at one.
    import matplotlib.pyplot as plt
    from data.load_manysig import load_manysig

    signals, meta = load_manysig(equalized=True, receivers=["1-1"])
    x = constellation_2d(signals, bins=60)
    print(x.shape, x.dtype)

    sums = x.sum(axis=(1, 2, 3))
    print("sum per picture: min", sums.min(), "max", sums.max())
    print("non-empty cells per picture, average:", (x > 0).sum(axis=(1, 2, 3)).mean(), "of", 60 * 60)

    # .T because histogram2d puts I on the rows; transposed, I runs left-right and Q bottom-up, as in the paper
    plt.imshow(x[0, 0].T, origin="lower", extent=[-1, 1, -1, 1])
    plt.xlabel("I"); plt.ylabel("Q"); plt.title(f"signal 0, device {meta['tx'].iloc[0]}")
    plt.savefig("results/constellation_2d_signal0.png")