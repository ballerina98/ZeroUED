"""Spectrum modality: how much energy each frequency holds in the window (the size of the FFT). Never sees labels."""
### WHY - the size of the FFT forgets WHEN things happen in the window (a shift in time changes only the phase),
#   so the same kind of content at another place gives a similar spectrum; what the device does to frequencies
#   stays (the shape of its filters, its frequency offset = the whole spectrum shifted, the image from IQ imbalance)

import numpy as np

def spectrum(signals):
    # Turn loaded signals into spectra
    # signals: float32 array (N, 256, 2) from a loader (I and Q last)
    # returns: float32 array (N, 1, 256): 1 channel, 256 frequencies, 0 Hz in the middle
    #          each spectrum divided by its own largest value, so the loudness is gone (like norm: max_abs)
    x = signals[:, :, 0] + 1j * signals[:, :, 1]                  # (N, 256) complex: I + jQ
    s = np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1))     # (N, 256): size of each frequency
    peak = s.max(axis=1, keepdims=True)                           # one number per signal
    assert (peak > 0).all()                                       # an all-zero signal would divide by 0
    return (s / peak)[:, None, :].astype(np.float32)              # (N, 1, 256)