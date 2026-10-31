"""Separate erase/write generalization of connectome.hybrid's chunkwise WY rule.

S <- alpha*S; S <- S + k*(write*v - erase*k^T*S)^T.
When erase==write this is exactly the repository's existing gated-delta rule.
"""
import math

import torch
from torch.nn import functional as F


def recurrent(q, k, v, log_alpha, erase, write, state):
    outs = []
    for t in range(q.shape[2]):
        state = state * log_alpha[:, :, t, None, None].exp()
        delta = (write[:, :, t, None] * v[:, :, t]
                 - erase[:, :, t, None] * torch.einsum("bhk,bhkv->bhv", k[:, :, t], state))
        state = state + torch.einsum("bhk,bhv->bhkv", k[:, :, t], delta)
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], state))
    return torch.stack(outs, 2), state


def chunked(q, k, v, log_alpha, erase, write, state, chunk=64):
    B, H, L, _ = k.shape
    pad = (-L) % chunk
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        log_alpha, erase, write = (F.pad(t, (0, pad)) for t in (log_alpha, erase, write))
    n = (L + pad) // chunk
    q, k, v = (t.reshape(B, H, n, chunk, -1) for t in (q, k, v))
    g = log_alpha.reshape(B, H, n, chunk).cumsum(-1)
    erase, write = (t.reshape(B, H, n, chunk) for t in (erase, write))
    eye = torch.eye(chunk, device=q.device, dtype=q.dtype)
    lower = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    gap = (g[..., :, None] - g[..., None, :]).masked_fill(~lower, -math.inf).exp()
    strict = gap.masked_fill(eye.bool(), 0)
    system = eye + erase[..., :, None] * strict * (k @ k.transpose(-1, -2))
    solve = torch.linalg.solve_triangular(system, eye.expand_as(system), upper=False, unitriangular=True)
    w_v = solve @ (write[..., None] * v)
    w_k = solve @ ((erase * g.exp())[..., None] * k)
    scores = (q @ k.transpose(-1, -2)) * gap
    outs = []
    for i in range(n):
        update = w_v[:, :, i] - w_k[:, :, i] @ state
        outs.append((g[:, :, i, :, None].exp() * q[:, :, i]) @ state + scores[:, :, i] @ update)
        tail = (g[:, :, i, -1:] - g[:, :, i]).exp()[..., None]
        state = state * g[:, :, i, -1, None, None].exp() + (tail * k[:, :, i]).transpose(-1, -2) @ update
    return torch.cat(outs, 2)[:, :, :L], state
