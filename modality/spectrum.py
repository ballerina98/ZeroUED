"""Spectrum modality: how much energy each frequency holds in the window (the size of the FFT). Never sees labels."""
### WHY - the size of the FFT forgets WHEN things happen in the window (a shift in time changes only the phase),
#   so the same kind of content at another place gives a similar spectrum; what the device does to frequencies
#   stays (the shape of its filters, its frequency offset = the whole spectrum shifted, the image from IQ imbalance)

import numpy as np
import torch

def spectrum(signals, scale=None):
    # Turn loaded signals into spectra
    # signals: float32 array (N, 256, 2) from a loader (I and Q last)
    # scale: None = each spectrum by its own largest value, so the loudness is gone (like norm: max_abs)
    #        a number = every spectrum divided by it (one number fitted on the FIT signals of the fold)
    # returns: float32 array (N, 1, 256): 1 channel, 256 frequencies, 0 Hz in the middle
    x = signals[:, :, 0] + 1j * signals[:, :, 1]                  # (N, 256) complex: I + jQ
    s = np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1))     # (N, 256): size of each frequency
    if scale is None:
        scale = s.max(axis=1, keepdims=True)                      # one number per signal
        assert (scale > 0).all()                                  # an all-zero signal would divide by 0
    return (s / scale)[:, None, :].astype(np.float32)             # (N, 1, 256)


def spectrum_torch(x, scale):
    # The same for one batch during training: torch (B, 2, 256) -> (B, 1, 256)
    # Used only by CL, which changes the I/Q window first and then needs the spectrum of the changed window
    s = torch.fft.fftshift(torch.fft.fft(torch.complex(x[:, 0], x[:, 1]), dim=1), dim=1).abs()    # (B, 256)
    return (s / scale)[:, None]                                   # (B, 1, 256)
