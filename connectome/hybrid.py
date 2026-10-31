"""Streaming hybrid sequence stack built from 2025-2026 efficient-LLM blocks (RESEARCH_20261030_HYBRID.md).

A layer pattern string picks one sequence mixer per block, each followed by a SwiGLU MLP:

    c  gated short convolution (LFM2/LFM3): (B, C, h) = W x; z = causal depthwise conv_k(B * h); out = W_o(C * z)
    g  gated delta rule (Gated DeltaNet / Kimi Delta Attention with per-head scalar decay):
           S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T,   o_t = S_t^T q_t
       with short convolutions on q, k, v, L2-normalised q and k, per-head RMSNorm and a SiLU output gate
    s  sliding-window attention (LFM3): QK-RMSNorm, RoPE, a sigmoid gate per head, window `window` rows

Blocks use sandwich RMSNorm (pre- and post-mixer, pre- and post-MLP, as in LFM3). Every mixer keeps a fixed-size
causal state (conv tail, delta-rule matrix, key/value window), so the stack runs one chunk at a time with carried
state exactly like a GRU: running a sequence whole or in chunks gives the same outputs. The state is a flat tuple
of tensors so the trainer's detach() handles it.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

MIXERS = "cgs"
DELTA_CHUNK = 64
QKV_CONV = 4


def validate_hybrid(pattern: str, d: int, heads: int, window: int, conv: int, mlp: float):
    if not pattern or any(ch not in MIXERS for ch in pattern):
        raise ValueError(f"hybrid pattern must use only {MIXERS!r}, not {pattern!r}")
    if heads < 1 or d % heads or (d // heads) % 2:
        raise ValueError("hybrid width must split into an even head dimension")
    if window < 1 or conv < 2 or mlp <= 0:
        raise ValueError("hybrid window >= 1, conv >= 2 and mlp > 0 are required")


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def causal_conv(x, tail, weight):
    """Depthwise causal convolution over time. x (B, L, C), tail (B, k-1, C), weight (C, k). Returns y, new tail."""
    k = weight.shape[1]
    full = torch.cat([tail, x], 1)
    y = F.conv1d(full.transpose(1, 2), weight.unsqueeze(1), groups=weight.shape[0]).transpose(1, 2)
    return y, full[:, -(k - 1):]


def delta_rule_recurrent(q, k, v, log_a, beta, state):
    """Reference gated delta rule, one step at a time. q, k (B, H, L, dk), v (B, H, L, dv), log_a/beta (B, H, L)."""
    outs = []
    for t in range(q.shape[2]):
        kt, vt = k[:, :, t], v[:, :, t]
        state = state * log_a[:, :, t, None, None].exp()
        delta = vt - torch.einsum("bhk,bhkv->bhv", kt, state)
        state = state + torch.einsum("bhk,bhv->bhkv", kt * beta[:, :, t, None], delta)
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], state))
    return torch.stack(outs, 2), state


def delta_rule_chunked(q, k, v, log_a, beta, state, chunk: int = DELTA_CHUNK):
    """Chunkwise-parallel gated delta rule (WY form), equal to delta_rule_recurrent up to rounding.

    Within a chunk with start state S0 and cumulative log decay g, the updates u solve
    (I + diag(b) L) u = b * (v - exp(g) k S0), L[t, s] = exp(g_t - g_s) k_t.k_s for s < t, and
    o = exp(g) q S0 + (exp(g_t - g_s) q_t.k_s)_{s<=t} u,  S_end = exp(g_C) S0 + sum_s exp(g_C - g_s) k_s u_s^T.
    Padded rows have beta = 0 and no decay, so they leave the state unchanged.
    """
    B, H, L, _ = k.shape
    pad = (-L) % chunk
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        log_a, beta = F.pad(log_a, (0, pad)), F.pad(beta, (0, pad))
    n = (L + pad) // chunk
    q, k, v = (t.reshape(B, H, n, chunk, -1) for t in (q, k, v))
    g = log_a.reshape(B, H, n, chunk).cumsum(-1)
    beta = beta.reshape(B, H, n, chunk)
    lower = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    gap = (g[..., :, None] - g[..., None, :]).masked_fill(~lower, -math.inf).exp()  # exp(g_t - g_s), s <= t
    strict = gap.masked_fill(torch.eye(chunk, dtype=torch.bool, device=q.device), 0)
    system = torch.eye(chunk, device=q.device) + beta[..., :, None] * strict * (k @ k.transpose(-1, -2))
    solve = torch.linalg.solve_triangular(system, torch.eye(chunk, device=q.device).expand_as(system),
                                          upper=False, unitriangular=True)
    w_v = solve @ (beta[..., None] * v)
    w_k = solve @ ((beta * g.exp())[..., None] * k)
    scores = (q @ k.transpose(-1, -2)) * gap
    outs = []
    for i in range(n):
        u = w_v[:, :, i] - w_k[:, :, i] @ state
        outs.append((g[:, :, i, :, None].exp() * q[:, :, i]) @ state + scores[:, :, i] @ u)
        tail = (g[:, :, i, -1:] - g[:, :, i]).exp()[..., None]
        state = state * g[:, :, i, -1, None, None].exp() + (tail * k[:, :, i]).transpose(-1, -2) @ u
    return torch.cat(outs, 2)[:, :, :L], state


def rope(x, positions):
    """Rotary position embedding on the last dimension. x (B, H, L, dh), positions (L,)."""
    half = x.shape[-1] // 2
    freq = 10000 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = positions[:, None].float() * freq
    cos, sin = ang.cos(), ang.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class GatedShortConv(nn.Module):
    n_state = 1

    def __init__(self, d, conv):
        super().__init__()
        self.inp = nn.Linear(d, 3 * d, bias=False)
        self.weight = nn.Parameter(torch.randn(d, conv) / math.sqrt(conv))
        self.out = nn.Linear(d, d, bias=False)

    def init_state(self, x):
        return (x.new_zeros(x.shape[0], self.weight.shape[1] - 1, self.weight.shape[0]),)

    def forward(self, x, state):
        b, c, h = self.inp(x).chunk(3, -1)
        z, tail = causal_conv(b * h, state[0], self.weight)
        return self.out(c * z), (tail,)


class GatedDelta(nn.Module):
    n_state = 2

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Parameter(torch.randn(3 * d, QKV_CONV) / math.sqrt(QKV_CONV))
        self.ab = nn.Linear(d, 2 * heads)
        # per-head decay rates log-spaced from ~1e-3 to ~0.7 per row (memory of ~1,000 rows down to ~1 row)
        self.a_log = nn.Parameter(torch.linspace(math.log(1e-3), math.log(0.7), heads))
        self.dt_bias = nn.Parameter(torch.full((heads,), math.log(math.e - 1)))  # softplus(dt_bias) = 1
        self.norm = RMSNorm(self.dk)
        self.gate = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def init_state(self, x):
        B = x.shape[0]
        return (x.new_zeros(B, QKV_CONV - 1, self.conv.shape[0]), x.new_zeros(B, self.h, self.dk, self.dk))

    def heads(self, t):
        B, L, _ = t.shape
        return t.reshape(B, L, self.h, -1).transpose(1, 2)

    def forward(self, x, state, chunked=True):
        tail, mem = state
        qkv, tail = causal_conv(self.qkv(x), tail, self.conv)
        q, k, v = (self.heads(t) for t in F.silu(qkv).chunk(3, -1))
        q = F.normalize(q, dim=-1) / math.sqrt(self.dk)
        k = F.normalize(k, dim=-1)
        a, b = self.ab(x).float().transpose(1, 2).chunk(2, 1)
        log_a = -self.a_log.exp()[:, None] * F.softplus(a + self.dt_bias[:, None])
        beta = torch.sigmoid(b)
        with torch.autocast("cuda", enabled=False):
            core = delta_rule_chunked if chunked else delta_rule_recurrent
            o, mem = core(q.float(), k.float(), v.float(), log_a, beta, mem.float())
        o = self.norm(o.transpose(1, 2)).reshape(*x.shape[:2], -1)
        return self.out(o.to(x.dtype) * F.silu(self.gate(x))), (tail, mem)


_FLEX = {}


def window_attention_cuda(q, k, v, window: int, seen: int):
    """The sliding-window mask of SlidingAttention through compiled FlexAttention (RESEARCH_20261031_SCALE_LLM.md).

    The SDPA path with a boolean mask over mixed-precision inputs falls back to the math kernel, which stores
    every (L x (W + L)) score matrix: a 218M-parameter stack ran out of 24 GB at batch 32. FlexAttention skips
    fully masked blocks and never materialises scores. Inputs run in the autocast dtype, output in q's dtype.
    """
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    if "fn" not in _FLEX:
        _FLEX["fn"] = torch.compile(flex_attention, dynamic=False)
    L, W = q.shape[2], window
    key = (L, W, seen, q.device)
    if key not in _FLEX:
        def mask(b, h, qi, kj):
            qi = qi + W
            return (kj <= qi) & (qi - kj < W) & (kj >= W - seen)
        _FLEX[key] = create_block_mask(mask, None, None, L, W + L, device=q.device)
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else q.dtype
    out = _FLEX["fn"](q.to(dt), k.to(dt), v.to(dt), block_mask=_FLEX[key])
    return out.to(q.dtype)


class SlidingAttention(nn.Module):
    n_state = 3

    def __init__(self, d, heads, window):
        super().__init__()
        self.h, self.dh, self.window = heads, d // heads, window
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.gate = nn.Linear(d, heads)
        self.out = nn.Linear(d, d, bias=False)

    def init_state(self, x):
        B = x.shape[0]
        cache = x.new_zeros(B, self.h, self.window, self.dh)
        return cache, cache.clone(), x.new_zeros(1)

    def forward(self, x, state):
        """The cache holds the last `window` normalised, unrotated keys and values; `seen` counts filled slots."""
        kc, vc, seen = state
        B, L, _ = x.shape
        W = self.window
        q, k, v = (t.reshape(B, L, self.h, self.dh).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        k_all, v_all = torch.cat([kc, self.kn(k)], 2), torch.cat([vc, v], 2)
        pos = torch.arange(W + L, device=x.device)
        qr, kr = rope(self.qn(q), pos[W:]), rope(k_all, pos)
        if x.is_cuda:
            att = window_attention_cuda(qr, kr, v_all, W, int(seen.item()))
        else:
            qi, kj = pos[W:, None], pos[None, :]
            valid = (kj <= qi) & (qi - kj < W) & (kj >= W - seen.long())
            att = F.scaled_dot_product_attention(qr, kr, v_all, attn_mask=valid)
        att = att * torch.sigmoid(self.gate(x)).transpose(1, 2)[..., None]
        y = self.out(att.transpose(1, 2).reshape(B, L, -1))
        return y, (k_all[:, :, -W:], v_all[:, :, -W:], (seen + L).clamp(max=W))


class SwiGLU(nn.Module):
    def __init__(self, d, ratio):
        super().__init__()
        hidden = max(8, round(d * ratio / 8) * 8)
        self.up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        a, b = self.up(x).chunk(2, -1)
        return self.down(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, kind, d, heads, window, conv, mlp):
        super().__init__()
        self.mixer = {"c": lambda: GatedShortConv(d, conv), "g": lambda: GatedDelta(d, heads),
                      "s": lambda: SlidingAttention(d, heads, window)}[kind]()
        self.n1, self.n2, self.n3, self.n4 = (RMSNorm(d) for _ in range(4))
        self.mlp = SwiGLU(d, mlp)

    def forward(self, x, state):
        y, state = self.mixer(self.n1(x), state)
        x = x + self.n2(y)
        return x + self.n4(self.mlp(self.n3(x))), state


class HybridStack(nn.Module):
    """Drop-in replacement for an nn.GRU layer stack: forward(u, state) -> (out, state), state a flat tuple."""

    def __init__(self, d_in, d, pattern, heads=4, window=256, conv=7, mlp=3.0):
        super().__init__()
        validate_hybrid(pattern, d, heads, window, conv, mlp)
        self.inp = nn.Linear(d_in, d) if d_in != d else nn.Identity()
        self.blocks = nn.ModuleList(Block(ch, d, heads, window, conv, mlp) for ch in pattern)
        self.norm = RMSNorm(d)

    def init_state(self, x):
        return tuple(t for b in self.blocks for t in b.mixer.init_state(x))

    def forward(self, u, state=None):
        x = self.inp(u)
        if state is None:
            state = self.init_state(x)
        out, pos = [], 0
        for b in self.blocks:
            part = state[pos:pos + b.mixer.n_state]
            if self.training and torch.is_grad_enabled():
                # recompute block activations in the backward pass: batch 128 x 1,000 rows does not fit otherwise
                x, s = checkpoint(b, x, part, use_reentrant=False)
            else:
                x, s = b(x, part)
            out.extend(s)
            pos += b.mixer.n_state
        return self.norm(x), tuple(out)
