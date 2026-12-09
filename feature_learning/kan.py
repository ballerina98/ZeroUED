"""KAN feature learner: one KAN layer maps a signal (512 numbers) to n_features numbers.
It is trained by an ML approach (ml_approach/), e.g. AE."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA


# -----------------------------------------------------------------------------
# KANLinear: copied unchanged from efficient-kan (https://github.com/Blealtan/efficient-kan),
# via the old ZeroUED code (src/architectures/features_extractors/kan.py, L114-355).
# MIT License, Copyright (c) 2024 Huanqi Cao. Full text: efficient_kan_LICENSE.txt
# -----------------------------------------------------------------------------

class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

# MY COMM: The knots + 4 additional ones, so that it adds up to -1 and 1

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

# MY COMM: The learnable numbers - weight, spline weight, scaler

        self.base_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features))
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

# MY COMM: remaining settings

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(
            self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                (
                    torch.rand(self.grid_size + 1,
                               self.in_features, self.out_features)
                    - 1 / 2
                )
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order: -self.spline_order],
                    noise,
                )
            )
            if self.enable_standalone_scale_spline:
                # torch.nn.init.constant_(self.spline_scaler, self.scale_spline)
                torch.nn.init.kaiming_uniform_(
                    self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

# MY COMM: b_splines - the shapes at every input number - so for every input numberl 
# check the input -> take the knots -> add axis -> for each of the 18 intervals between knots, 1 if x lies in it, 0 othervise
# Rounds 1 to 4 - each new shape is built from two neighb.shapes of the round beforel every round has one shape fwer and is one degree smoother
# Check the results is 50 512 14 and return it

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = (
            self.grid
        )  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1:] - x)
                / (grid[:, k + 1:] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

# MY COMM: From points to coefficients; 
# What happens: the reverse of evaluating a curve - given points, find the 14 coeff whose spline goes through them
# It is run only when the layer is created...  with n = 11 points. With 14 coefficients and only 11 points there are many exact solutions; 
# lstsq returns the one with the smallest coefficients. update_grid would also use it, but it is never called.

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(
            0, 1
        )  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        solution = torch.linalg.lstsq(
            A, B
        ).solution  # (in_features, grid_size + spline_order, out_features)
        result = solution.permute(
            2, 0, 1
        )  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

# Multiplies every curve's 14 coeff by its own scale; the result is s*ck, what each curve actually uses
# property means it's computed fresh every time it is read, so the gradient reaches both c ans s

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

# What the layer computes on the batch -- check the last size, remember the shape and flatten to 50, 512
# SiLU part - SiLU on all 50x512 numbers;
# The spline part
# SiLU part + spline part
# feature j = sum of SiLU on 512inputs + sum of spline on 512 with one sum on 14 intervals of the b_splines


    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        original_shape = x.shape
        x = x.view(-1, self.in_features)

        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        output = base_output + spline_output

        output = output.view(*original_shape[:-1], self.out_features)
        return output

# MY COMM: update_grid - never called (not here, not in the old ZeroUED code)
# Why it exists: the KAN paper updates the grid during training, so the inputs never fall outside the knots.
# Since it is never called, our knots never move: -1.8 ... 1.8 in the encoder.
# That is fine for the encoder: its inputs are in [-1, 1].
# The decoder's inputs are the 20 features, which can go beyond ±1.6 (its outermost knots, order 3);
# there its splines are zero and only SiLU is left.

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(
            splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
            )
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] +
                        2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(
                self.grid_size + 1, dtype=torch.float32, device=x.device
            ).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.grid_eps * grid_uniform + \
            (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1,
                               device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1,
                               device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(
            self.curve2coeff(x, unreduced_spline_output))

# MY COMM: regularization_loss - never called (not here, not in the old ZeroUED code)
# The KAN paper adds a penalty to the loss that pushes most curves towards zero, so the trained network
# is sparse and easier to read. The exact penalty needs every curve's output, which efficient-kan never
# stores, so it approximates it from the spline coefficients.
# If it were used: loss = task loss + lambda * regularization_loss(). We don't use it.

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )


# -----------------------------------------------------------------------------
# Our part: the encoder (gives the features) and the decoder (used only for AE training).
# -----------------------------------------------------------------------------
class KANEncoder(torch.nn.Module):
    """One KAN layer: a signal (2, 256), flattened to in_features numbers, becomes n_features numbers."""

    def __init__(self, in_features, n_features, grid_size, spline_order):
        super().__init__()
        self.kan = KANLinear(in_features, n_features, grid_size=grid_size, spline_order=spline_order)

    def forward(self, x):                                # torch (B, 2, 256) -> (B, n_features)
        return self.kan(x.reshape(len(x), -1))

# MY COMM: encode = forward for a whole set, when nothing is trained (detector every eval_every epochs,
# DC's regrouping). Same call as PCAEncoder.encode, so the detector code is the same for PCA and KAN.
# numpy in/out for K-means; no_grad: no training here (and .numpy() needs it); chunks: memory stays small.

    @torch.no_grad()
    def encode(self, x, batch_size=1024):
        """Same use as PCAEncoder.encode: numpy (N, 2, 256) -> numpy (N, n_features)."""
        self.eval()
        device = next(self.parameters()).device
        out = [self(torch.from_numpy(x[i:i + batch_size]).to(device)).cpu()
               for i in range(0, len(x), batch_size)]
        return torch.cat(out).numpy()


class KANWithPCABranch(KANEncoder):
    """The first submission's "SVD init": features = KAN(x) + PCA(x). The PCA part is a Linear layer holding the
    PCA directions of the FIT signals, frozen (never trained), bias 0, added without /10, as the old KANS_Encoder."""

    def __init__(self, in_features, n_features, grid_size, spline_order):
        super().__init__(in_features, n_features, grid_size, spline_order)
        self.branch = torch.nn.Linear(in_features, n_features)
        self.branch.requires_grad_(False)                # frozen: the optimizer never changes it

    def fit_branch(self, x_fit):
        """Put the PCA directions of the FIT signals into the branch. Call once, before training."""
        pca = PCA(n_components=self.branch.out_features, svd_solver="full").fit(x_fit.reshape(len(x_fit), -1))
        with torch.no_grad():
            self.branch.weight.copy_(torch.from_numpy(pca.components_).float())
            self.branch.bias.zero_()
        return self

    def forward(self, x):                                # torch (B, ...) -> (B, n_features)
        flat = x.reshape(len(x), -1)
        return self.kan(flat) + self.branch(flat)


class KANDecoder(torch.nn.Module):
    """One KAN layer back: n_features numbers -> out_features numbers (a rebuilt signal). Used only by AE."""

    def __init__(self, n_features, out_features, grid_size, spline_order):
        super().__init__()
        self.kan = KANLinear(n_features, out_features, grid_size=grid_size, spline_order=spline_order)

    def forward(self, z):                                # (B, n_features) -> (B, out_features)
        return self.kan(z)


if __name__ == "__main__":
    # Quick check on 8 fake signals: shapes and parameter counts (the paper reports 143K for the KAN encoder).
    x = np.random.default_rng(0).uniform(-1, 1, size=(8, 2, 256)).astype(np.float32)
    encoder = KANEncoder(in_features=512, n_features=20, grid_size=10, spline_order=4)
    decoder = KANDecoder(n_features=20, out_features=512, grid_size=10, spline_order=3)

    z = encoder.encode(x)
    print("features:", z.shape)
    print("rebuilt:", tuple(decoder(torch.from_numpy(z)).shape))

    def count(model):
        return sum(p.numel() for p in model.parameters())
    print("encoder parameters:", count(encoder), "  of which spline weights:", encoder.kan.spline_weight.numel())
    print("decoder parameters:", count(decoder))