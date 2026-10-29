"""Low-rank, row-local residual features before recurrent input compression."""
import math

from torch import nn
from torch.nn import functional as F


def validate_input_interaction(kind, rank, d_in, extra):
    if kind not in ("", "bilinear", "additive"):
        raise ValueError("input_interaction must be bilinear or additive")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0 or bool(kind) != bool(rank):
        raise ValueError("input_interaction requires a positive integer interaction_rank")
    if kind and (not d_in or any(extra.get(k) for k in ("in_mlp", "book_encoder", "drop_cols"))):
        raise ValueError("input_interaction requires a plain input projection without dropped columns")


class InputInteraction(nn.Module):
    """Matched bilinear and additive branches; zero output preserves the base predictor.

    Both modes have exactly the same matrices. The additive control has two
    nonlinear projections; only the bilinear mode multiplies their coordinates.
    """

    def __init__(self, features, width, rank, kind):
        super().__init__()
        validate_input_interaction(kind, rank, width, {})
        if not kind or features < 1 or width < 1:
            raise ValueError("input interaction needs positive dimensions and an active mode")
        self.kind = kind
        self.left = nn.Linear(features, rank, bias=False)
        self.right = nn.Linear(features, rank, bias=False)
        self.out = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, features):
        left, right = self.left(features), self.right(features)
        interaction = left * right if self.kind == "bilinear" else (F.silu(left) + F.silu(right)) / math.sqrt(2)
        return self.out(interaction)
