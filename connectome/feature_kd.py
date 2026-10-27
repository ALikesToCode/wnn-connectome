"""Training-only hidden-feature distillation from the online teacher (RESEARCH.md, deep research idea 1).

A whitened PCA basis of the teacher's penultimate features (the activation fed to its head2) is fit once,
in float64, on post-warm-up rows of a few train sequences, then kept fixed. A linear head maps the
student's top recurrent output to those K components at the same row. The head lives here, outside
SeqModel: it never enters the model's state_dict, so checkpoints load strictly and exports never see it.
"""
from __future__ import annotations

import torch
from torch import nn

from connectome.data import WARMUP
from connectome.online_teacher import teacher_outputs


@torch.no_grad()
def fit_whitened_pca(blocks, k):
    """blocks: iterable of (n_i, C) feature rows. Returns mean (C,), basis (C, k) and the explained
    variance share, float64, so that (f - mean) @ basis has identity covariance on these rows
    (population normalization), leading components first."""
    n, shift, s1, s2 = 0, None, 0.0, 0.0
    for f in blocks:
        f = f.double()
        shift = f.mean(0) if shift is None else shift   # sums around a rough mean avoid cancellation
        d = f - shift
        n, s1, s2 = n + len(f), s1 + d.sum(0), s2 + d.T @ d
    m = s1 / n
    lam, vec = torch.linalg.eigh(s2 / n - torch.outer(m, m))
    lam, vec = lam.flip(0), vec.flip(1)
    if not 1 <= k <= len(lam) or not lam[k - 1] > 1e-6 * lam[0]:
        raise ValueError(f"teacher features have fewer than {k} well-conditioned principal directions")
    return shift + m, vec[:, :k] / lam[:k].sqrt(), float(lam[:k].sum() / lam.clamp_min(0).sum())


def row_weighted_mse(pred, target, row_w):
    """pred/target (B, T, K), row_w (B, T, 1): row-weighted MSE of each component, averaged over K."""
    return ((row_w * (pred - target) ** 2).sum((0, 1)) / row_w.sum((0, 1)).clamp_min(1e-6)).mean()


class FeatureKD(nn.Module):
    """Fixed whitening of teacher features plus a trained linear head on the student's top RNN output."""

    def __init__(self, hidden, mean, basis):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("basis", basis.float())
        self.head = nn.Linear(hidden, basis.shape[1])
        self.top = None

    def project(self, z):
        """Teacher features (..., C) -> whitened components (..., K), float32."""
        return (z.float() - self.mean) @ self.basis

    def attach(self, model):
        """Keep the top recurrent layer's output of each training-mode forward. A hook, so SeqModel itself
        is unchanged; eval-mode passes keep nothing."""
        def hook(module, args, output):
            self.top = output[0] if module.training else None
        return model.rnns[-1].register_forward_hook(hook)

    def loss(self, target, row_w, lo=0):
        """Head on rows lo: of the last kept top output vs whitened targets (B, rows, K), row weights
        (B, rows, 1)."""
        return row_weighted_mse(self.head(self.top[:, lo:].float()), target, row_w)


def fit_feature_kd(teacher, split, idx, k, hidden, device, chunk=16):
    """Whitened PCA of the teacher's head2 input on post-warm-up rows of split sequences idx, and a new
    head from width hidden. Returns the module (on device) and the explained variance share."""
    x = split.batch(idx)[0]

    def blocks():
        for a in range(0, len(x), chunk):
            xb = torch.from_numpy(x[a:a + chunk]).to(device)
            yield teacher_outputs(teacher, xb, chunk, lambda z: z[:, WARMUP:].flatten(0, 1).double())[1]

    mean, basis, explained = fit_whitened_pca(blocks(), k)
    return FeatureKD(hidden, mean, basis).to(device), explained
