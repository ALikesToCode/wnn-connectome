"""Stateful sequence model trained on GPU and run step by step on CPU at test time.

Per step t, with x_t the 112 raw features:

    f_t = [x_t, x_t - x_{t-1}, x_t - ema_a1(x)_t, ...]     (causal feature transform)
    u_t = act_in(W_in ((f_t - mean) / std) + b_in)          (input projection; skipped if d_in == 0)
    h^1_t = RNN_1(u_t, h^1_{t-1}),  h^l_t = RNN_l(h^{l-1}_t, h^l_{t-1}) (+ h^{l-1}_t if residual)
    y_t = head(h^L_t)                                       (linear, MLP, or histogram expectation)

The first row of a sequence has x_{t-1} = x_t (diff 0) and ema = x_t. ema_a(x)_t =
ema_{t-1} + a (x_t - ema_{t-1}). GRU/LSTM cells follow torch.nn exactly;
opt-in minGRU blocks use a positive diagonal recurrence (see min_gru.py).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from connectome.book import BookEncoder
from connectome.boundary_norm import BoundaryNorm, validate_boundary_norm
from connectome.causal_scale import CausalScale, validate_causal_scale
from connectome.hybrid import HybridStack, validate_hybrid
from connectome.input_interaction import InputInteraction, validate_input_interaction
from connectome.lattice import SUPPORT as LATTICE_SUPPORT
from connectome.min_gru import MinGRU, validate_min_gru_tau
from connectome.objectives import histogram_mean
from connectome.order_flow import N_FLOW, ordinal_order_flow

N_FEATURES = 112
# column groups whose changes count as events: i0 prices, volumes, trades; i1 prices, volumes, trades; a0-a7
EVENT_GROUPS = ((0, 22), (22, 44), (44, 52), (52, 74), (74, 96), (96, 104), (104, 112))
EVENT_RATES = (0.01, 0.001)
# groups for cross-sectional statistics and realized volatility: the 8 book sides, 4 trade blocks, a0-a7
XS_GROUPS = ((0, 11), (11, 22), (22, 33), (33, 44), (44, 48), (48, 52),
             (52, 63), (63, 74), (74, 85), (85, 96), (96, 100), (100, 104), (104, 112))
VOL_RATES = (0.05, 0.005)
PRICE_COLS = tuple(range(0, 22)) + tuple(range(52, 74))      # i0 and i1 price-like columns


@dataclass
class ModelConfig:
    feat_diff: bool = True
    ema_alphas: tuple[float, ...] = ()
    d_in: int = 128
    in_act: str = "silu"          # none | relu | silu | tanh
    rnn: str = "gru"              # gru | lstm | mingru | hybrid (connectome/hybrid.py, pattern in extra)
    hidden: int = 128
    layers: int = 2
    residual: bool = False
    head_hidden: int = 0
    head_act: str = "silu"
    out_scale: float = 1.0        # multiplies the head output (kept fixed, not learned)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.extra.get("in_squash", "") not in IN_SQUASH:
            raise ValueError(f"in_squash must be one of {sorted(IN_SQUASH)}")
        validate_boundary_norm(self)
        validate_causal_scale(self)
        validate_min_gru_tau(self.rnn, self.extra.get("min_gru_tau_max", 0))
        if self.rnn == "hybrid":
            if self.layers != 1 or self.residual or self.extra.get("event_rnn") or self.extra.get("instrument_memory"):
                raise ValueError("hybrid is one stack: layers 1, no residual, event_rnn or instrument memory")
            validate_hybrid(self.extra.get("hybrid", ""), self.hidden, *self.hybrid_args()[1:])
        validate_input_interaction(self.extra.get("input_interaction", ""),
                                   self.extra.get("interaction_rank", 0), self.d_in, self.extra)
        memory = self.extra.get("instrument_memory", 0)
        if not isinstance(memory, int) or memory < 0:
            raise ValueError("instrument_memory must be a nonnegative integer")
        if memory and (self.rnn != "gru" or not self.feat_diff or self.extra.get("event_rnn")
                       or self.extra.get("drop_cols") or self.extra.get("instrument_clock", "event") not in ("event", "row")):
            raise ValueError("instrument memory requires GRU, differences, an event/row clock, and no event_rnn/drop_cols")
        if self.extra.get("lattice_aux", "") not in ("", "joint", "independent"):
            raise ValueError("lattice_aux must be joint or independent")

    def hybrid_args(self):
        e = self.extra
        return (e.get("hybrid", ""), int(e.get("hybrid_heads", 4)), int(e.get("hybrid_window", 256)),
                int(e.get("hybrid_conv", 7)), float(e.get("hybrid_mlp", 3.0)))

    @property
    def n_feat(self) -> int:
        n = N_FEATURES * (1 + int(self.feat_diff) + len(self.ema_alphas))
        if self.extra.get("events"):
            n += len(EVENT_GROUPS) * (2 + len(EVENT_RATES))
        if self.extra.get("anchor"):
            n += N_FEATURES
        if self.extra.get("fe_xs"):
            n += 4 * len(XS_GROUPS)
        if self.extra.get("fe_vol"):
            n += len(XS_GROUPS) * len(VOL_RATES)
        if self.extra.get("fe_evd"):
            n += N_FEATURES
        if self.extra.get("fe_ext"):
            n += 3 * len(PRICE_COLS)
        if self.extra.get("fe_ofi"):
            n += N_FLOW
        return n

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "ModelConfig":
        d = json.loads(s)
        d["ema_alphas"] = tuple(d.get("ema_alphas", ()))
        return cls(**d)


IN_SQUASH = ("", "asinh", "clip8")


def squash_inputs(u: torch.Tensor, mode: str) -> torch.Tensor:
    """Bound standardized inputs: some columns reach hundreds of standard deviations
    (runs/input_tails_20261031). asinh keeps sign and order and is near-identity for |u| < 1."""
    if mode == "asinh":
        return torch.asinh(u)
    if mode == "clip8":
        return u.clamp(-8.0, 8.0)
    return u


def act(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "none":
        return x
    if name == "relu":
        return F.relu(x)
    if name == "silu":
        return F.silu(x)
    if name == "tanh":
        return torch.tanh(x)
    raise ValueError(name)


class SeqModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        validate_boundary_norm(cfg)
        self.cfg = cfg
        nf = cfg.n_feat
        self.register_buffer("feat_mean", torch.zeros(nf))
        self.register_buffer("feat_std", torch.ones(nf))
        self.register_buffer("ema_alphas", torch.tensor(list(cfg.ema_alphas), dtype=torch.float32))
        width = nf
        if cfg.extra.get("fe_ofi") and cfg.extra.get("drop_cols"):
            raise ValueError("fe_ofi does not support drop_cols; derived features would bypass the column mask")
        if cfg.extra.get("book_encoder"):
            if not cfg.feat_diff or not cfg.d_in:
                raise ValueError("book_encoder requires first differences and an input projection")
            if cfg.extra.get("drop_cols"):
                raise ValueError("book_encoder does not support drop_cols")
            self.book_encoder = BookEncoder(int(cfg.extra.get("in_mlp", 0)) or cfg.d_in)
        if cfg.d_in:
            mlp = int(cfg.extra.get("in_mlp", 0))
            self.inp = nn.Linear(nf, mlp or cfg.d_in)
            if mlp:
                self.inp2 = nn.Linear(mlp, cfg.d_in)
            width = cfg.d_in
            # optional dropped raw columns: their input weights stay exactly zero, so exports stay valid
            drop = [int(c) for c in cfg.extra.get("drop_cols", [])]
            if drop:
                keep = torch.ones(nf)
                for b in range(nf // 112):
                    keep[[b * 112 + c for c in drop]] = 0
                with torch.no_grad():
                    self.inp.weight.mul_(keep)
                self.inp.weight.register_hook(lambda g, k=keep: g * k.to(g.device))
        rnn_cls = nn.GRU if cfg.rnn == "gru" else nn.LSTM
        self.rnns = nn.ModuleList()
        for _ in range(cfg.layers):
            if cfg.rnn == "hybrid":
                pattern, heads, window, conv, mlp = cfg.hybrid_args()
                self.rnns.append(HybridStack(width, cfg.hidden, pattern, heads, window, conv, mlp))
            elif cfg.rnn == "mingru":
                self.rnns.append(MinGRU(width, cfg.hidden, tau_max=cfg.extra.get("min_gru_tau_max", 0)))
            else:
                self.rnns.append(rnn_cls(width, cfg.hidden, batch_first=True))
            width = cfg.hidden
        # event-clocked branch: a GRU over the first layer's outputs that steps only on i0 price events
        # (rows where any of columns 0-21 changes) and holds its state in between; the head sees both clocks
        ev_h = int(cfg.extra.get("event_rnn", 0))
        if ev_h:
            self.ev_rnn = nn.GRU(cfg.hidden, ev_h, batch_first=True)
            width += ev_h
        memory = cfg.extra.get("instrument_memory", 0)
        if memory:
            # Each branch sees one instrument's 52 raw values and 52 first differences,
            # before the shared input projection. The ordinary row clock remains active.
            self.instrument_in = nn.ModuleList([nn.Linear(104, memory) for _ in range(2)])
            self.instrument_rnns = nn.ModuleList([nn.GRU(memory, memory, batch_first=True) for _ in range(2)])
            width += 3 * memory  # two private states and their elementwise cross-instrument interaction
        if cfg.head_hidden:
            self.head1 = nn.Linear(width, cfg.head_hidden)
            self.head2 = nn.Linear(cfg.head_hidden, 2)
        else:
            self.head = nn.Linear(width, 2)
        # training-only auxiliary head: targets at other time offsets (see train.py --aux); never exported
        n_aux = int(cfg.extra.get("aux", 0))
        if n_aux:
            self.aux_head = nn.Linear(width, 2 * n_aux)
        self.aux_out = None
        hist_bins = int(cfg.extra.get("hist_bins", 0))
        if cfg.extra.get("hist_readout") and hist_bins < 2:
            raise ValueError("hist_readout requires at least two histogram bins")
        if hist_bins:
            if hist_bins < 2:
                raise ValueError("hist_bins must be at least 2")
            self.hist_head = nn.Linear(width, 2 * hist_bins)
        self.hist_out = None
        # training-only exact-lattice heads, one per label class (connectome/lattice.py); never exported
        lattice = self.cfg.extra.get("lattice_aux", "")
        if lattice:
            self.lattice_heads = nn.ModuleList([nn.Linear(width, n * n if lattice == "joint" else 2 * n)
                                                for n in LATTICE_SUPPORT])
        self.lattice_feat = None
        if cfg.extra.get("input_interaction"):
            # Install after ordinary weights and preserve their seeded RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.input_interaction = InputInteraction(nf, cfg.d_in, cfg.extra["interaction_rank"],
                                                          cfg.extra["input_interaction"])
        if cfg.extra.get("causal_scale"):
            with torch.random.fork_rng(devices=[]):
                self.causal_scale = CausalScale(cfg.extra["causal_scale"], XS_GROUPS)
        if cfg.extra.get("boundary_norm"):
            self.boundary_norms = nn.ModuleList([
                BoundaryNorm(width, cfg.extra["boundary_norm"]) for width in (cfg.d_in, cfg.hidden)])

    # ---- causal feature transform -------------------------------------------------
    def init_feat_state(self, x0: torch.Tensor):
        """x0: (B, 112) first row. Returns (x_prev, ema (B, K, 112), *optional states).

        events: age (B, G) rows since each group last changed, rate (B, R, G) EMAs of the change indicator.
        anchor: running sum (B, 112) and row count (B, 1) for the expanding mean.
        """
        k = len(self.cfg.ema_alphas)
        st = [x0.clone(), x0.unsqueeze(1).expand(-1, k, -1).clone()]
        if self.cfg.extra.get("events"):
            g = len(EVENT_GROUPS)
            st += [x0.new_zeros(len(x0), g), x0.new_zeros(len(x0), len(EVENT_RATES), g)]
        if self.cfg.extra.get("anchor"):
            st += [x0.new_zeros(len(x0), N_FEATURES, dtype=torch.float64), x0.new_zeros(len(x0), 1, dtype=torch.float64)]
        if self.cfg.extra.get("fe_vol"):
            st += [x0.new_zeros(len(x0), len(VOL_RATES), len(XS_GROUPS))]
        if self.cfg.extra.get("fe_evd"):
            st += [x0.clone(), x0.new_zeros(len(x0), 22)]
        if self.cfg.extra.get("fe_ext"):
            st += [x0[:, list(PRICE_COLS)].clone(), x0[:, list(PRICE_COLS)].clone()]
        return tuple(st)

    def features(self, x: torch.Tensor, fstate):
        """x: (B, T, 112). Returns f (B, T, n_feat) and the new feature state."""
        x_prev, ema, *rest = fstate
        parts = [x]
        if self.cfg.feat_diff:
            prev = torch.cat([x_prev.unsqueeze(1), x[:, :-1]], dim=1)
            parts.append(x - prev)
        new_ema = ema
        if len(self.cfg.ema_alphas):
            emas = ema_scan(x, ema, self.ema_alphas)            # (B, T, K, 112)
            parts.extend((x.unsqueeze(2) - emas).unbind(2))
            new_ema = emas[:, -1]
        new_rest = []
        if self.cfg.extra.get("events"):
            age0, rate0 = rest[0], rest[1]
            rest = rest[2:]
            prev = torch.cat([x_prev.unsqueeze(1), x[:, :-1]], dim=1)
            chg = torch.stack([(x[..., a:b] != prev[..., a:b]).any(-1) for a, b in EVENT_GROUPS], -1).to(x.dtype)
            t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype).view(1, -1, 1)
            last = torch.where(chg > 0, t, torch.full_like(chg, -1.0)).cummax(1).values
            age = torch.where(last >= 0, t - last, age0.unsqueeze(1) + t + 1)
            rates = ema_scan(chg, rate0, torch.tensor(EVENT_RATES))           # (B, T, R, G)
            parts += [chg, torch.log1p(age), rates.flatten(2)]
            new_rest += [age[:, -1].clone(), rates[:, -1].clone()]
        if self.cfg.extra.get("anchor"):
            s0, n0 = rest[0], rest[1]
            cs = s0.unsqueeze(1) + x.double().cumsum(1)
            n = n0.unsqueeze(1) + torch.arange(1, x.shape[1] + 1, device=x.device, dtype=torch.float64).view(1, -1, 1)
            parts.append(x - (cs / n).to(x.dtype))
            new_rest += [cs[:, -1].clone(), n[:, -1].clone()]
            rest = rest[2:]
        if self.cfg.extra.get("fe_xs"):
            for a, b in XS_GROUPS:
                g = x[..., a:b]
                parts += [g.mean(-1, keepdim=True), g.std(-1, keepdim=True),
                          g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)]
        if self.cfg.extra.get("fe_vol") or self.cfg.extra.get("fe_evd"):
            prev = torch.cat([x_prev.unsqueeze(1), x[:, :-1]], dim=1)
        if self.cfg.extra.get("fe_vol"):
            d2 = torch.stack([((x[..., a:b] - prev[..., a:b]) ** 2).mean(-1) for a, b in XS_GROUPS], -1)
            v = ema_scan(d2, rest[0], torch.tensor(VOL_RATES))              # (B, T, R, G)
            parts.append(torch.log(v.flatten(2) + 1e-4))
            new_rest.append(v[:, -1].clone())
            rest = rest[1:]
        if self.cfg.extra.get("fe_evd"):
            # value at the last i0 price event (inclusive) and the i0 price jump made there, held until the next
            ax0, jump0 = rest[0], rest[1]
            ev = (x[..., :22] != prev[..., :22]).any(-1)
            t = torch.arange(x.shape[1], device=x.device).view(1, -1)
            last = torch.where(ev, t, torch.full_like(t, -1)).cummax(1).values
            seen = (last >= 0).unsqueeze(-1)
            li = last.clamp(min=0).unsqueeze(-1)
            ax = torch.where(seen, x.gather(1, li.expand(-1, -1, N_FEATURES)), ax0.unsqueeze(1))
            jumps = x[..., :22] - prev[..., :22]
            jp = torch.where(seen, jumps.gather(1, li.expand(-1, -1, 22)), jump0.unsqueeze(1))
            parts += [jp, (x - ax)[..., 22:]]
            new_rest += [ax[:, -1].clone(), jp[:, -1].clone()]
            rest = rest[2:]
        if self.cfg.extra.get("fe_ext"):
            # running extremes of the price ladders since the sequence start
            xp = x[..., list(PRICE_COLS)]
            hi = torch.maximum(xp.cummax(1).values, rest[0].unsqueeze(1))
            lo = torch.minimum(xp.cummin(1).values, rest[1].unsqueeze(1))
            parts += [xp - hi, xp - lo, hi - lo]
            new_rest += [hi[:, -1].clone(), lo[:, -1].clone()]
        if self.cfg.extra.get("fe_ofi"):
            parts.append(ordinal_order_flow(x, x_prev))
        return torch.cat(parts, dim=-1), (x[:, -1].clone(), new_ema, *new_rest)

    # ---- forward over a chunk ---------------------------------------------------
    def forward(self, x: torch.Tensor, state=None):
        """x: (B, T, 112). state = (feature state, [rnn states]) or None at sequence start."""
        n_states = len(self.rnns) + int(hasattr(self, "ev_rnn")) + 2 * int(hasattr(self, "instrument_rnns"))
        fresh = state is None
        if fresh:
            fstate, hs = self.init_feat_state(x[:, 0]), [None] * n_states
        else:
            fstate, hs = state
        scale_state = None
        if hasattr(self, "causal_scale") and not fresh:
            if not isinstance(fstate, (tuple, list)) or len(fstate) != 4:
                raise ValueError("causal_scale requires its two carried statistics after the canonical feature state")
            fstate, scale_state = fstate[:2], fstate[2:]
        x_prev = fstate[0]
        f, fstate = self.features(x, fstate)
        u = squash_inputs((f - self.feat_mean) / self.feat_std, self.cfg.extra.get("in_squash", ""))
        raw_u = u
        drop = float(self.cfg.extra.get("dropout", 0.0)) if self.training else 0.0
        if self.cfg.d_in:
            projected = self.inp(u)
            if hasattr(self, "causal_scale"):
                addition, scale_state = self.causal_scale(u[..., :N_FEATURES], scale_state, ema_scan)
                projected = projected + addition
                fstate = (*fstate, *scale_state)
            if hasattr(self, "input_interaction"):
                projected = projected + self.input_interaction(u)
            if hasattr(self, "book_encoder"):
                projected = projected + self.book_encoder(u)
            u = act(self.cfg.in_act, projected)
            if hasattr(self, "inp2"):
                u = act(self.cfg.in_act, self.inp2(u))
        new_hs = []
        first = None
        for layer, (rnn, h) in enumerate(zip(self.rnns, hs)):
            if hasattr(self, "boundary_norms"):
                u = self.boundary_norms[layer](u)
            if drop:
                u = F.dropout(u, drop, True)
            out, h = rnn(u, h)
            u = out + u if (self.cfg.residual and out.shape[-1] == u.shape[-1]) else out
            new_hs.append(h)
            first = out if first is None else first
        if hasattr(self, "ev_rnn"):
            prev = torch.cat([x_prev.unsqueeze(1), x[:, :-1]], dim=1)
            ev = (x[..., :22] != prev[..., :22]).any(-1)
            he, h_ev = event_scan(self.ev_rnn, first, ev, hs[-1])
            new_hs.append(h_ev)
            u = torch.cat([u, he], -1)
        if hasattr(self, "instrument_rnns"):
            prev = torch.cat([x_prev.unsqueeze(1), x[:, :-1]], dim=1)
            memories = []
            for k, (encoder, rnn) in enumerate(zip(self.instrument_in, self.instrument_rnns)):
                a, b = 52 * k, 52 * (k + 1)
                own = torch.cat([raw_u[..., a:b], raw_u[..., 112 + a:112 + b]], -1)
                inp = F.silu(encoder(own))
                if self.cfg.extra.get("instrument_clock", "event") == "event":
                    ev = (x[..., a:b] != prev[..., a:b]).any(-1)
                    if fresh:
                        ev[:, 0] = True
                    he, h = event_scan(rnn, inp, ev, hs[len(self.rnns) + k])
                else:
                    he, h = rnn(inp, hs[len(self.rnns) + k])
                memories.append(he)
                new_hs.append(h)
            u = torch.cat([u, *memories, memories[0] * memories[1]], -1)
        if self.cfg.head_hidden:
            y = self.head2(act(self.cfg.head_act, self.head1(u)))
        else:
            y = self.head(u)
        self.aux_out = self.aux_head(u) if (self.training and hasattr(self, "aux_head")) else None
        hist_readout = bool(self.cfg.extra.get("hist_readout"))
        logits = (self.hist_head(u).reshape(*u.shape[:-1], 2, -1)
                  if hasattr(self, "hist_head") and (self.training or hist_readout) else None)
        self.hist_out = logits if self.training else None
        self.lattice_feat = u if (self.training and hasattr(self, "lattice_heads")) else None
        if hist_readout:
            y = histogram_mean(logits)
        return y * self.cfg.out_scale, (fstate, new_hs)


def event_scan(rnn: nn.GRU, inp: torch.Tensor, ev: torch.Tensor, h0):
    """Run rnn only over rows where ev is true, holding its output in between.

    inp (B, T, D), ev (B, T) bool, h0 (1, B, H) or None. Returns per-row outputs (B, T, H), where row t
    carries the state after the last event at or before t (h0 before the first one), and the final state.
    """
    B, T, _ = inp.shape
    H = rnn.hidden_size
    if h0 is None:
        h0 = inp.new_zeros(1, B, H)
    n = ev.sum(1)
    if int(n.max()) == 0:
        return h0[0].unsqueeze(1).expand(B, T, H), h0
    t = torch.arange(T, device=inp.device)
    key = torch.where(ev, t, t + T)                         # event rows first, in time order
    idx = key.argsort(1)[:, :int(n.max())]
    packed_in = inp.gather(1, idx.unsqueeze(-1).expand(-1, -1, inp.shape[-1]))
    lengths = n.clamp(min=1).cpu()
    out, hn = rnn(nn.utils.rnn.pack_padded_sequence(packed_in, lengths, batch_first=True, enforce_sorted=False), h0)
    out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=idx.shape[1])
    hn = torch.where((n > 0).view(1, B, 1), hn, h0)
    k = ev.long().cumsum(1)                                 # events seen so far, per row
    held = out.gather(1, (k - 1).clamp(min=0).unsqueeze(-1).expand(-1, -1, H))
    return torch.where((k > 0).unsqueeze(-1), held, h0[0].unsqueeze(1)), hn


def ema_scan(x: torch.Tensor, ema0: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """EMA over time for several decay rates. x (B, T, D), ema0 (B, K, D) -> (B, T, K, D).

    ema_t = (1 - a) ema_{t-1} + a x_t, computed in closed form with cumulative sums in
    float64 over blocks so it stays exact enough for T up to a few thousand.
    """
    B, T, D = x.shape
    out = []
    for k in range(alphas.numel()):
        a = float(alphas[k])
        e = ema0[:, k]
        res = torch.empty(B, T, D, device=x.device, dtype=x.dtype)
        # keep (1-a)^-block well inside float64 range
        block = max(4, min(256, int(150 / max(1e-12, -math.log10(1 - a)))))
        for s in range(0, T, block):
            xb = x[:, s:s + block].double()
            n = xb.shape[1]
            p = torch.arange(1, n + 1, device=x.device, dtype=torch.float64)
            decay = (1 - a) ** p                                   # (n,)
            # ema_{s+j} = (1-a)^{j+1} e + a * sum_{i<=j} (1-a)^{j-i} x_{s+i}
            w = (1 - a) ** (-p + 1)                                # (n,) = (1-a)^{-(i)} for i=0..n-1
            cs = torch.cumsum(xb * w.view(1, n, 1), dim=1)
            eb = decay.view(1, n, 1) * e.double().unsqueeze(1) + a * cs * ((1 - a) ** (p - 1)).view(1, n, 1)
            res[:, s:s + n] = eb.to(x.dtype)
            e = res[:, s + n - 1]
        out.append(res)
    return torch.stack(out, dim=2)
