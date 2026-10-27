"""Row-local order-book encoder; convolution is over depth, never over time."""
import torch
from torch import nn
from torch.nn import functional as F


class BookEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv1d(8, 16, 3, padding=1)
        self.conv2 = nn.Conv1d(16, 8, 3, padding=1)
        self.proj = nn.Linear(2 * 11 * 8, width)

    def forward(self, f):
        """Standardized raw + first-difference features (..., 224 or more) -> (..., width).

        Each instrument has bid/ask prices and sizes at 11 levels, plus their four difference
        channels. These are anonymized coordinates, not recovered physical prices or volumes.
        """
        books = []
        for off in (0, 52):
            books.append(torch.stack([f[..., block + off + side:block + off + side + 11]
                                      for block in (0, 112) for side in (0, 11, 22, 33)], -2))
        b = torch.stack(books, -3).reshape(-1, 8, 11)
        h = F.silu(self.conv2(F.silu(self.conv1(b))))
        return self.proj(h.reshape(*f.shape[:-1], 2 * 11 * 8))
