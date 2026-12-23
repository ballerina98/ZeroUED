"""CNN feature learner: a 1D CNN maps a signal (2, 256) to n_features numbers.
As the old Simple_CNN_1D (src/architectures/features_extractors/cnn.py). Trained by an ML approach (ml_approach/)."""

import torch
from torch import nn
from sklearn.decomposition import PCA


def block(c_in, c_out):
    """conv -> ReLU -> BatchNorm -> halve the length -> conv -> ReLU -> BatchNorm (the old order)."""
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=3), nn.ReLU(), nn.BatchNorm1d(c_out),
        nn.MaxPool1d(2),
        nn.Conv1d(c_out, c_out, kernel_size=3), nn.ReLU(), nn.BatchNorm1d(c_out),
    )


class CNNEncoder(nn.Module):
    """4 blocks (16, 32, 64, 128 channels), then one linear layer to n_features.
    Per signal: (2, 256) -> (16, 125) -> (32, 59) -> (64, 26) -> (128, 10) -> 1280 -> n_features."""

    def __init__(self, n_features, channels=(16, 32, 64, 128), length=256, c_in=2):
        super().__init__()
        layers = []                                           # c_in input channels: 2 = I and Q, 1 = the FFT
        for c in channels:
            layers.append(block(c_in, c))
            c_in = c
            length = (length - 2) // 2 - 2                    # conv: -2, pool: /2, conv: -2
        self.blocks = nn.Sequential(*layers)
        self.linear = nn.Linear(c_in * length, n_features)    # 128 x 10 = 1280 -> n_features

    def forward(self, x):                                     # torch (B, 2, 256) -> (B, n_features)
        return self.linear(self.blocks(x).flatten(1))

    @torch.no_grad()
    def encode(self, x, batch_size=1024):
        """Same as KANEncoder.encode: numpy (N, 2, 256) -> numpy (N, n_features). Here eval() matters:
        BatchNorm then uses its running averages, so each signal's features don't depend on the others."""
        self.eval()
        device = next(self.parameters()).device
        out = [self(torch.from_numpy(x[i:i + batch_size]).to(device)).cpu()
               for i in range(0, len(x), batch_size)]
        return torch.cat(out).numpy()


def up_block(c_in, c_out, size, last=False):
    """The encoder's block backwards: conv -> ReLU -> BatchNorm -> stretch the length to `size` -> conv
    (-> ReLU -> BatchNorm, except in the last block: the rebuilt signal must be free to go negative)."""
    layers = [nn.ConvTranspose1d(c_in, c_in, kernel_size=3), nn.ReLU(), nn.BatchNorm1d(c_in),
              nn.Upsample(size=size),                         # undo the max-pool: repeat values up to the old length
              nn.ConvTranspose1d(c_in, c_out, kernel_size=3)]
    if not last:
        layers += [nn.ReLU(), nn.BatchNorm1d(c_out)]
    return nn.Sequential(*layers)


class CNNDecoder(nn.Module):
    """The CNNEncoder backwards: n_features numbers -> a rebuilt signal. Used only by AE.
    It sees ONLY the n_features numbers (the old AE_CNN_1D rebuilt from its 1792-number conv map instead).
    Per signal: n_features -> 1280 -> (128, 10) -> (64, 26) -> (32, 59) -> (16, 125) -> (2, 256) -> 512."""

    def __init__(self, n_features, channels=(16, 32, 64, 128), length=256, c_out=2):
        super().__init__()
        sizes = []                                            # the encoder's length before each max-pool
        for _ in channels:
            sizes.append(length - 2)                          # 254, 123, 57, 24
            length = (length - 2) // 2 - 2                    # the same arithmetic as in CNNEncoder
        self.shape = (channels[-1], length)                   # (128, 10): where the encoder's blocks ended
        self.linear = nn.Linear(n_features, channels[-1] * length)    # n_features -> 1280
        outs = (c_out,) + tuple(channels[:-1])                # each block's output channels: 2 (FFT: 1), 16, 32, 64
        self.blocks = nn.Sequential(*[up_block(channels[i], outs[i], sizes[i], last=(i == 0))
                                      for i in reversed(range(len(channels)))])    # blocks 4, 3, 2, 1

    def forward(self, z):                                     # torch (B, n_features) -> (B, 512)
        x = self.linear(z).reshape(len(z), *self.shape)       # (B, 1280) -> (B, 128, 10)
        return self.blocks(x).flatten(1)                      # (B, 2, 256) -> (B, 512), as KANDecoder


# -----------------------------------------------------------------------------
# 2D CNN, for pictures (the 2D constellation): as the old Simple_CNN_2D
# -----------------------------------------------------------------------------

def block2d(c_in, c_out):
    """conv -> ReLU -> BatchNorm -> halve the size (the old Simple_CNN_2D block: ONE conv, not two as in 1D)."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel_size=3), nn.ReLU(), nn.BatchNorm2d(c_out), nn.MaxPool2d(2))


class CNN2DEncoder(nn.Module):
    """4 blocks (16, 32, 64, 128 channels), then one linear layer to n_features, then / 10 (the old code divided
    the 2D CNN's features by 10, always, with or without its PCA branch).
    Per picture: (1, 60, 60) -> (16, 29, 29) -> (32, 13, 13) -> (64, 5, 5) -> (128, 1, 1) -> 128 -> n_features."""

    def __init__(self, n_features, side=60, channels=(16, 32, 64, 128), width=None):
        super().__init__()
        width = width or side                                 # None = a square picture; spectrogram: side 40, width 28
        layers, c_in = [], 1                                  # 1 input channel: the picture
        for c in channels:
            layers.append(block2d(c_in, c))
            c_in = c
            side, width = (side - 2) // 2, (width - 2) // 2   # conv: -2, pool: /2
        self.blocks = nn.Sequential(*layers)
        self.linear = nn.Linear(c_in * side * width, n_features)   # 128 x 1 x 1 = 128 -> n_features

    def forward(self, x):                                     # torch (B, 1, 60, 60) -> (B, n_features)
        return self.linear(self.blocks(x).flatten(1)) / 10    # OLD: features / 10

    @torch.no_grad()
    def encode(self, x, batch_size=1024):
        """Same as CNNEncoder.encode: numpy (N, 1, 60, 60) -> numpy (N, n_features), in eval mode."""
        self.eval()
        device = next(self.parameters()).device
        out = [self(torch.from_numpy(x[i:i + batch_size]).to(device)).cpu()
               for i in range(0, len(x), batch_size)]
        return torch.cat(out).numpy()


class CNN2DDecoder(nn.Module):
    """The CNN2DEncoder backwards: n_features numbers -> a rebuilt picture, flattened. Used only by AE.
    Per picture: n_features -> 128 -> (128, 1, 1) -> (64, 5, 5) -> (32, 13, 13) -> (16, 29, 29) -> (1, 60, 60) -> 3600."""

    def __init__(self, n_features, side=60, channels=(16, 32, 64, 128), width=None):
        super().__init__()
        width = width or side                                 # as in CNN2DEncoder
        sizes = []                                            # the encoder's size before each max-pool
        for _ in channels:
            sizes.append((side - 2, width - 2))               # 58, 27, 11, 3 (both sides)
            side, width = (side - 2) // 2, (width - 2) // 2
        self.shape = (channels[-1], side, width)              # (128, 1, 1): where the encoder's blocks ended
        self.linear = nn.Linear(n_features, channels[-1] * side * width)   # n_features -> 128
        outs = (1,) + tuple(channels[:-1])                    # each block's output channels: 1, 16, 32, 64
        layers = []
        for i in reversed(range(len(channels))):              # blocks 4, 3, 2, 1
            layers += [nn.Upsample(size=sizes[i]),            # undo the max-pool: back to the size before it
                       nn.ConvTranspose2d(channels[i], outs[i], kernel_size=3)]    # undo the conv: +2
            if i > 0:                                         # the last one stays free (no ReLU, no BatchNorm)
                layers += [nn.ReLU(), nn.BatchNorm2d(outs[i])]
        self.blocks = nn.Sequential(*layers)

    def forward(self, z):                                     # torch (B, n_features) -> (B, 3600)
        x = self.linear(z).reshape(len(z), *self.shape)       # (B, 128) -> (B, 128, 1, 1)
        return self.blocks(x).flatten(1)                      # (B, 1, 60, 60) -> (B, 3600), as KANDecoder


class CNN2DWithPCABranch(CNN2DEncoder):
    """The old Simple_CNN_2D with svd_init: features = CNN(x) / 10 + PCA(x). The PCA part is a Linear layer holding
    the PCA directions of the FIT pictures, frozen (never trained), bias 0 (as KANWithPCABranch)."""

    def __init__(self, n_features, side=60, channels=(16, 32, 64, 128)):
        super().__init__(n_features, side, channels)
        self.branch = nn.Linear(side * side, n_features)
        self.branch.requires_grad_(False)                     # frozen: the optimizer never changes it

    def fit_branch(self, x_fit):
        """Put the PCA directions of the FIT pictures into the branch. Call once, before training."""
        pca = PCA(n_components=self.branch.out_features, svd_solver="full").fit(x_fit.reshape(len(x_fit), -1))
        with torch.no_grad():
            self.branch.weight.copy_(torch.from_numpy(pca.components_).float())
            self.branch.bias.zero_()
        return self

    def forward(self, x):                                     # torch (B, 1, 60, 60) -> (B, n_features)
        return super().forward(x) + self.branch(x.reshape(len(x), -1))


class CNNWithPCABranch(CNNEncoder):
    """The old Simple_CNN_1D with svd_init: features = CNN(x) + PCA(x), no /10 (as the old 1D code). The PCA part is a
    Linear layer holding the PCA directions of the FIT signals, frozen (never trained), bias 0 (as KANWithPCABranch)."""

    def __init__(self, n_features, channels=(16, 32, 64, 128), length=256):
        super().__init__(n_features, channels, length)
        self.branch = nn.Linear(2 * length, n_features)       # 2 x 256 = 512 numbers per signal -> n_features
        self.branch.requires_grad_(False)                     # frozen: the optimizer never changes it

    def fit_branch(self, x_fit):
        """Put the PCA directions of the FIT signals into the branch. Call once, before training."""
        pca = PCA(n_components=self.branch.out_features, svd_solver="full").fit(x_fit.reshape(len(x_fit), -1))
        with torch.no_grad():
            self.branch.weight.copy_(torch.from_numpy(pca.components_).float())
            self.branch.bias.zero_()
        return self

    def forward(self, x):                                     # torch (B, 2, 256) -> (B, n_features)
        return super().forward(x) + self.branch(x.reshape(len(x), -1))


if __name__ == "__main__":
    # Quick check on 8 fake signals: shapes and number of learnable numbers.
    import numpy as np
    x = np.random.default_rng(0).uniform(-1, 1, size=(8, 2, 256)).astype(np.float32)
    encoder = CNNEncoder(n_features=20)
    z = encoder.encode(x)
    print("features:", z.shape)
    print("parameters:", sum(p.numel() for p in encoder.parameters()))

    decoder = CNNDecoder(n_features=20)
    print("rebuilt:", tuple(decoder(torch.from_numpy(z)).shape))
    print("decoder parameters:", sum(p.numel() for p in decoder.parameters()))