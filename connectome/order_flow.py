"""Causal ordinal multi-level flow proxies, not recovered physical order flow.

The Cont--Kukanov--Stoikov queue-change equation is applied at each of 11
levels in each instrument. Within-column price comparisons use only the current
and previous row. Sigmoid(size coordinate) supplies a bounded positive proxy;
it does NOT invert the separate size transforms or recover shares/contracts.
Clipping can hide price changes. No comparison across price columns is made.

References: https://arxiv.org/html/1011.6402v3 (section 2.1),
https://arxiv.org/html/1907.06230v2 (section 3.1).
"""
import torch


N_FLOW = 22


def ordinal_order_flow(x, x_prev):
    """(B,T,112), preceding raw row (B,112) -> (B,T,22), instrument then depth.

    At a sequence start, passing x[:,0] as x_prev gives a zero first-row flow.
    Chunk callers carry the last raw row, not a newly initialized price/size.
    Features are unnormalized; the model must fit their statistics on train only.
    """
    if x.ndim != 3 or x.shape[-1] != 112 or x.shape[1] == 0:
        raise ValueError("flow needs nonempty (B,T,112) raw inputs")
    if x_prev.shape != (x.shape[0], 112):
        raise ValueError("flow preceding row must have shape (B,112)")
    prev = torch.cat([x_prev.unsqueeze(1), x[:, :-1]], 1)
    out = []
    for off in (0, 52):
        bid, ask = x[..., off:off + 11], x[..., off + 11:off + 22]
        pb, pa = prev[..., off:off + 11], prev[..., off + 11:off + 22]
        qb, qa = torch.sigmoid(x[..., off + 22:off + 33]), torch.sigmoid(x[..., off + 33:off + 44])
        old_qb = torch.sigmoid(prev[..., off + 22:off + 33])
        old_qa = torch.sigmoid(prev[..., off + 33:off + 44])
        buy = torch.where(bid > pb, qb, torch.where(bid < pb, -old_qb, qb - old_qb))
        sell = torch.where(ask < pa, qa, torch.where(ask > pa, -old_qa, qa - old_qa))
        out.append(buy - sell)
    return torch.cat(out, -1)
