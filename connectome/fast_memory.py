"""A small causal residual memory with target-trained observable-error updates.

Inputs contain fitted-normalized raw features followed by fitted-normalized
differences. Each call is one reset window; callers retain raw-input differencing
across reset boundaries. A completed block changes only later predictions.
"""
from __future__ import annotations

from numbers import Integral

import torch
from torch import nn

BLOCK_ROWS = 16
WINDOW_ROWS = 512
DECAY = .95
STEP_SIZE = .5
NORMALIZATION_EPS = 1e-6
RAW_CHANNELS = 112


def _unit(values):
    return values / (values.square().sum(-1, keepdim=True) + NORMALIZATION_EPS).sqrt()


class FastMemory(nn.Module):
    """Block-delayed key/value memory; no targets enter the inference update."""

    def __init__(self, mode="delta", rank=8):
        super().__init__()
        if mode not in ("delta", "hebbian"):
            raise ValueError("mode must be delta or hebbian")
        if isinstance(rank, bool) or not isinstance(rank, Integral) or rank < 1:
            raise ValueError("rank must be a positive integer")
        self.mode, self.rank = mode, int(rank)
        self.key = nn.Linear(2 * RAW_CHANNELS, self.rank)
        self.query = nn.Linear(2 * RAW_CHANNELS, self.rank)
        self.value = nn.Linear(RAW_CHANNELS, self.rank)
        self.head = nn.Linear(self.rank, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features):
        """Return residuals for one independent (batch, 1..512, 224) window.

        The previous key is zero at a reset, then follows the previous row across
        16-row blocks. The final partial block divides its statistics by its actual
        length. Its terminal update is unused because the next call resets state.
        """
        if (not isinstance(features, torch.Tensor) or features.ndim != 3
                or features.shape[0] < 1 or not 1 <= features.shape[1] <= WINDOW_ROWS
                or features.shape[2] != 2 * RAW_CHANNELS or not features.is_floating_point()):
            raise ValueError("features must be floating (batch, 1..512, 224) windows")
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")
        keys, queries = _unit(self.key(features)), _unit(self.query(features))
        values = self.value(features[..., RAW_CHANNELS:]).tanh()
        previous = torch.cat([torch.zeros_like(keys[:, :1]), keys[:, :-1]], 1)
        memory = features.new_zeros(features.shape[0], self.rank, self.rank)
        outputs = []
        for start in range(0, features.shape[1], BLOCK_ROWS):
            stop = min(start + BLOCK_ROWS, features.shape[1])
            query = queries[:, start:stop]
            outputs.append(self.head(torch.bmm(query, memory.transpose(1, 2))))
            key = previous[:, start:stop]
            cross = torch.bmm(values[:, start:stop].transpose(1, 2), key) / (stop - start)
            update = cross
            if self.mode == "delta":
                autocorrelation = torch.bmm(key.transpose(1, 2), key) / (stop - start)
                update = cross - torch.bmm(memory, autocorrelation)
            memory = DECAY * memory + STEP_SIZE * update
        return torch.cat(outputs, 1)

    @torch.no_grad()
    def export_arrays(self):
        """Independent C-contiguous FP32 Linear arrays, keyed by state_dict names."""
        if any(not torch.isfinite(parameter).all() for parameter in self.parameters()):
            raise ValueError("cannot export nonfinite memory parameters")
        return {name: value.detach().cpu().float().numpy().copy(order="C")
                for name, value in self.state_dict().items()}
