"""Spectrogram modality: the spectrum of short pieces of the window, one piece after another. Never sees labels."""
### WHY - like the spectrum, but it keeps a rough time course inside the window (which piece holds what)

import numpy as np
import torch

def spectrogram(signals, piece=40, step=8, scale=None):
    # Turn loaded signals into time-frequency pictures
    # signals: float32 array (N, 256, 2) from a loader (I and Q last)
    # piece: samples per piece (40 = two repeats of the 20-sample short preamble at 25 MS/s); step: samples between starts
    # scale: None = each picture by its own largest value, so the loudness is gone
    #        a number = every picture divided by it (one number fitted on the FIT signals of the fold)
    # returns: float32 array (N, 1, piece, n_pieces) = (N, 1, 40, 28): frequency down the rows, pieces across
    x = signals[:, :, 0] + 1j * signals[:, :, 1]                  # (N, 256) complex: I + jQ
    starts = range(0, x.shape[1] - piece + 1, step)              # 0, 8, ..., 216 -> 28 pieces
    pieces = np.stack([x[:, s:s + piece] for s in starts], axis=2)           # (N, 40, 28)
    s = np.abs(np.fft.fftshift(np.fft.fft(pieces, axis=1), axes=1))           # FFT of each piece, no taper
    if scale is None:
        scale = s.max(axis=(1, 2), keepdims=True)                 # one number per signal
        assert (scale > 0).all()                                  # an all-zero signal would divide by 0
    return (s / scale)[:, None].astype(np.float32)                # (N, 1, 40, 28)


def spectrogram_torch(x, scale, piece=40, step=8):
    # The same for one batch during training: torch (B, 2, 256) -> (B, 1, 40, 28)
    # Used only by CL, which changes the I/Q window first and then needs the spectrogram of the changed window
    pieces = torch.complex(x[:, 0], x[:, 1]).unfold(1, piece, step).transpose(1, 2)     # (B, 28, 40) -> (B, 40, 28)
    s = torch.fft.fftshift(torch.fft.fft(pieces, dim=1), dim=1).abs()
    return (s / scale)[:, None]                                   # (B, 1, 40, 28)
