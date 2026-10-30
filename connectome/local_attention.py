"""Fixed GRU128 controls and a causal 128-row recurrent attention branch."""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from connectome.model import N_FEATURES, ModelConfig, SeqModel

HEADS = 2
HEAD_DIM = 16
WIDTH = HEADS * HEAD_DIM
WINDOW = 128
QUERY_BLOCK = 128
BRANCH_SEED = 20261030

AttentionCache = tuple[torch.Tensor, torch.Tensor]


class LocalAttentionModel(SeqModel):
    """Use the ordinary RNG for the GRU and an isolated seed for added tensors.

    Callers seed the ordinary model exactly as for ``SeqModel``. Attention state
    is ``(feature_state, [h0, h1, (keys, values)])``; the other arms retain the
    ordinary two-state layout. No carried tensor is detached here.
    """

    def __init__(self, arm: Literal["base", "instant", "attention"], seed: int = 0):
        if arm not in ("base", "instant", "attention"):
            raise ValueError("arm must be base, instant or attention")
        super().__init__(ModelConfig())
        self.arm = arm
        self.seed = seed
        if arm == "base":
            return
        with torch.random.fork_rng(devices=[]):
            # Seed CPU initialization without changing any accelerator RNG.
            torch.random.default_generator.manual_seed(BRANCH_SEED + seed)
            self.q_proj = nn.Linear(128, WIDTH)
            self.k_proj = nn.Linear(128, WIDTH)
            self.v_proj = nn.Linear(128, WIDTH)
            self.out_proj = nn.Linear(WIDTH, 2, bias=False)
            nn.init.zeros_(self.out_proj.weight)
        self.age_bias = nn.Parameter(torch.zeros(HEADS, WINDOW))

    def forward_hidden(self, x: torch.Tensor, state=None):
        """Return final-layer rows and ordinary feature/GRU state, without a cache."""
        if x.ndim != 3 or x.shape[-1] != N_FEATURES or min(x.shape[:2]) < 1:
            raise ValueError("inputs must have nonempty shape (batch, time, 112)")
        if state is None:
            fstate, hs = self.init_feat_state(x[:, 0]), [None, None]
        else:
            fstate, hs = state
            if len(hs) != 2:
                raise ValueError("forward_hidden requires the ordinary two GRU states")
        features, fstate = self.features(x, fstate)
        hidden = F.silu(self.inp((features - self.feat_mean) / self.feat_std))
        new_hs = []
        for rnn, h in zip(self.rnns, hs):
            hidden, h = rnn(hidden, h)
            new_hs.append(h)
        return hidden, (fstate, new_hs)

    def _validate_cache(self, hidden: torch.Tensor, cache: AttentionCache):
        if not isinstance(cache, tuple) or len(cache) != 2:
            raise ValueError("attention cache must be a (keys, values) tuple")
        keys, values = cache
        if (keys.ndim != 4 or keys.shape != values.shape
                or keys.shape[0] != hidden.shape[0]
                or keys.shape[1] >= WINDOW or keys.shape[2:] != (HEADS, HEAD_DIM)):
            raise ValueError("cache must have shape (batch, at most 127, 2, 16)")
        if any(t.device != hidden.device or t.dtype != hidden.dtype for t in cache):
            raise ValueError("cache dtype and device must match hidden states")

    def _attend_block(self, queries, keys, values, query_start, key_start):
        query_rows = torch.arange(query_start, query_start + queries.shape[1], device=queries.device)
        key_rows = torch.arange(key_start, key_start + keys.shape[1], device=queries.device)
        ages = query_rows[:, None] - key_rows[None, :]
        scores = queries.transpose(1, 2) @ keys.transpose(1, 2).transpose(-2, -1)
        scores = scores * (HEAD_DIM ** -0.5) + self.age_bias[:, ages.clamp(0, WINDOW - 1)]
        invalid = (ages < 0) | (ages >= WINDOW)
        weights = scores.masked_fill(invalid, -torch.inf).softmax(-1)
        context = weights @ values.transpose(1, 2)
        return context.transpose(1, 2).flatten(2)

    def attention_context(self, hidden: torch.Tensor, cache: AttentionCache | None = None):
        """Return (B, T, 32) retrieval and live, compact (B, <=127, 2, 16) K/V.

        Query blocks bound score storage; each block still reads its full local
        history, including earlier blocks and the caller's carried cache.
        """
        if self.arm == "base":
            raise ValueError("the base arm has no attention branch")
        if hidden.ndim != 3 or hidden.shape[-1] != 128 or min(hidden.shape[:2]) < 1:
            raise ValueError("hidden states must have nonempty shape (batch, time, 128)")
        shape = (*hidden.shape[:2], HEADS, HEAD_DIM)
        queries = self.q_proj(hidden).reshape(shape)
        keys = self.k_proj(hidden).reshape(shape)
        values = F.silu(self.v_proj(hidden)).reshape(shape)
        prefix = 0
        if cache is not None:
            self._validate_cache(hidden, cache)
            prefix = cache[0].shape[1]
            keys, values = (torch.cat((old, new), dim=1) for old, new in zip(cache, (keys, values)))
        contexts = []
        for start in range(0, hidden.shape[1], QUERY_BLOCK):
            stop = min(start + QUERY_BLOCK, hidden.shape[1])
            key_start, key_stop = max(0, prefix + start - WINDOW + 1), prefix + stop
            contexts.append(self._attend_block(queries[:, start:stop], keys[:, key_start:key_stop],
                                               values[:, key_start:key_stop], prefix + start, key_start))
        # Cloning avoids retaining an entire projected chunk after caller detach.
        new_cache = keys[:, -(WINDOW - 1):].clone(), values[:, -(WINDOW - 1):].clone()
        return torch.cat(contexts, dim=1), new_cache

    def forward(self, x: torch.Tensor, state=None):
        if self.arm == "base":
            return super().forward(x, state)
        cache = None
        ordinary_state = state
        if self.arm == "attention" and state is not None:
            fstate, hs = state
            if len(hs) != 3:
                raise ValueError("attention state requires two GRU states and a K/V cache")
            ordinary_state, cache = (fstate, hs[:2]), hs[2]
        hidden, (fstate, hs) = self.forward_hidden(x, ordinary_state)
        if self.arm == "instant":
            context = F.silu(self.v_proj(hidden))
        else:
            context, cache = self.attention_context(hidden, cache)
            hs.append(cache)
        return self.head(hidden) + self.out_proj(context), (fstate, hs)
