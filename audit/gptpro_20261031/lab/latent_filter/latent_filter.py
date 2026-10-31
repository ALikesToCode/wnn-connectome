"""Experimental bounded-evidence, event-anchored absolute-target adapter.

Not an exact Bayesian filter: its bounded "precision" is a learned information
weight, not a calibrated posterior variance. No training labels or future rows
are accepted at inference. Original competition repository remains untouched.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

GROUPS = ((22, 52), (52, 104), (104, 112))


class EventBeliefAdapter(nn.Module):
    def __init__(self, hidden=128, width=16, transition_clock="price"):
        super().__init__()
        if transition_clock not in ("price", "row"):
            raise ValueError("transition_clock must be price or row")
        self.transition_clock = transition_clock
        self.hidden, self.width = hidden, width
        self.encoder = nn.Linear(224 + hidden + 6, width)
        self.proposals = nn.Linear(width, 20)
        self.bridge = nn.Parameter(torch.zeros(2))
        self.gate = nn.Parameter(torch.zeros(2))
        self.register_buffer('feature_mean', torch.zeros(224))
        self.register_buffer('feature_std', torch.ones(224))

    @staticmethod
    def detach_state(state):
        return {key: value.detach() for key, value in state.items()}

    def step(self, x, h, p, state=None):
        b = x.shape[0]
        fresh = state is None
        if fresh:
            state = dict(previous=x, anchor=x.new_zeros(b, 2),
                         anchor_precision=x.new_ones(b, 2), slots=x.new_zeros(b, 4, 2),
                         strengths=x.new_zeros(b, 4, 2), belief=x.new_zeros(b, 2),
                         regime=x.new_zeros(b, 3), age=x.new_zeros(b, 1))
        difference = x - state['previous']
        price_change = (difference[:, :22] != 0).any(-1)
        i1_change = (difference[:, 52:104] != 0).any(-1)
        price_event = torch.ones(b, dtype=torch.bool, device=x.device) if fresh else price_change
        event = torch.ones_like(price_event) if self.transition_clock == "row" else price_event
        age = torch.where(price_event[:, None], torch.zeros_like(state['age']), state['age'] + 1)
        # Prefix-only rates/magnitudes. First row contributes no artificial jump.
        obs_regime = torch.stack((price_change.to(x.dtype), i1_change.to(x.dtype),
                                  torch.log1p(difference[:, :22].abs().mean(-1))), -1)
        regime = .99 * state['regime'] + .01 * obs_regime
        normalized = ((torch.cat((x, difference), -1) - self.feature_mean) / self.feature_std).clamp(-8, 8)
        context = torch.cat((normalized, h, p.clamp(-2, 2), regime, torch.log1p(age)), -1)
        proposal = self.proposals(torch.tanh(self.encoder(context)))
        prior_mean, prior_precision = 2 * torch.tanh(proposal[:, :2]), .25 + .75 * torch.sigmoid(proposal[:, 2:4])
        carry = 0. if fresh else .5 * torch.sigmoid(self.bridge)
        transitioned = carry * state['belief'] + (1 - carry) * prior_mean
        anchor = torch.where(event[:, None], transitioned, state['anchor'])
        anchor_precision = torch.where(event[:, None], prior_precision, state['anchor_precision'])
        proposed_slots = 2 * torch.tanh(proposal[:, 4:12].reshape(b, 4, 2))
        proposed_strengths = torch.sigmoid(proposal[:, 12:20].reshape(b, 4, 2))
        updates = torch.stack([price_event | (difference[:, a:z] != 0).any(-1) for a,z in GROUPS]
                              + [torch.ones_like(event)], -1)
        slots = torch.where(updates[..., None], proposed_slots, state['slots'])
        strengths = torch.where(updates[..., None], proposed_strengths, state['strengths'])
        precision_slots = 2 * strengths / (1 + strengths.sum(1, keepdim=True))
        precision = anchor_precision + precision_slots.sum(1)
        belief = (anchor_precision * anchor + (precision_slots * slots).sum(1)) / precision
        output = p + .25 * torch.tanh(self.gate) * (belief - p.clamp(-2, 2))
        new_state = dict(previous=x, anchor=anchor, anchor_precision=anchor_precision,
                         slots=slots, strengths=strengths, belief=belief, regime=regime, age=age)
        trace = dict(events=event, updates=updates, regime=regime, anchor=anchor,
                     slots=slots, precision=precision, belief=belief)
        return output, new_state, trace

    def forward(self, x, h, p, state=None, trace=True, parallel=False):
        if (x.ndim != 3 or x.shape[-1] != 112 or h.shape != (*x.shape[:2], self.hidden)
                or p.shape != (*x.shape[:2], 2) or x.shape[1] == 0):
            raise ValueError('expected aligned (B,T,112), (B,T,hidden), (B,T,2) nonempty inputs')
        if parallel:
            return self.forward_parallel(x, h, p, state, trace)
        outputs, traces = [], []
        for t in range(x.shape[1]):
            output, state, row_trace = self.step(x[:,t], h[:,t], p[:,t], state)
            outputs.append(output)
            if trace:
                traces.append(row_trace)
        return torch.stack(outputs, 1), state, ({k: torch.stack([r[k] for r in traces], 1)
                                                 for k in traces[0]} if trace else {})

    @staticmethod
    def affine_scan(a, b, initial):
        """Inclusive parallel prefix of s_t=a_t*s_(t-1)+b_t, no divisions."""
        offset = 1
        while offset < a.shape[1]:
            old_a, old_b = a, b
            a = torch.cat((old_a[:, :offset], old_a[:, offset:] * old_a[:, :-offset]), 1)
            b = torch.cat((old_b[:, :offset], old_b[:, offset:] + old_a[:, offset:] * old_b[:, :-offset]), 1)
            offset *= 2
        return a * initial[:, None] + b

    @staticmethod
    def last_update(values, mask, initial):
        """Carry latest marked value; all masks must be current/past-row based."""
        b, t = mask.shape
        index = torch.arange(1, t + 1, device=values.device)[None].expand(b, -1)
        index = torch.where(mask, index, torch.zeros_like(index)).cummax(1).values
        source = torch.cat((initial[:, None], values), 1)
        index = index.reshape(b, t, *([1] * (values.ndim - 2))).expand_as(values)
        return source.gather(1, index)

    def forward_parallel(self, x, h, p, state=None, trace=True):
        # Proposals depend only on known context, so dense projections batch over T.
        b, t, _ = x.shape
        fresh = state is None
        if fresh:
            state = dict(previous=x[:, 0], anchor=x.new_zeros(b, 2),
                         anchor_precision=x.new_ones(b, 2), slots=x.new_zeros(b, 4, 2),
                         strengths=x.new_zeros(b, 4, 2), belief=x.new_zeros(b, 2),
                         regime=x.new_zeros(b, 3), age=x.new_zeros(b, 1))
        previous = torch.cat((state['previous'][:, None], x[:, :-1]), 1)
        difference = x - previous
        price_change = (difference[..., :22] != 0).any(-1)
        i1_change = (difference[..., 52:104] != 0).any(-1)
        first = torch.arange(t, device=x.device)[None] == 0
        price_event = price_change | (first if fresh else torch.zeros_like(first))
        event = torch.ones_like(price_event) if self.transition_clock == 'row' else price_event
        index = torch.arange(1, t + 1, device=x.device, dtype=x.dtype)[None].expand(b, -1)
        last_price = torch.where(price_event, index, torch.zeros_like(index)).cummax(1).values
        age = (index - last_price + torch.where(last_price == 0, state['age'], torch.zeros_like(last_price)))[..., None]
        obs_regime = torch.stack((price_change.to(x.dtype), i1_change.to(x.dtype),
                                  torch.log1p(difference[..., :22].abs().mean(-1))), -1)
        regime = self.affine_scan(torch.full_like(obs_regime, .99), .01 * obs_regime, state['regime'])
        normalized = ((torch.cat((x, difference), -1) - self.feature_mean) / self.feature_std).clamp(-8, 8)
        context = torch.cat((normalized, h, p.clamp(-2, 2), regime, torch.log1p(age)), -1)
        proposal = self.proposals(torch.tanh(self.encoder(context)))
        prior_mean = 2 * torch.tanh(proposal[..., :2])
        prior_precision = .25 + .75 * torch.sigmoid(proposal[..., 2:4])
        anchor_precision = self.last_update(prior_precision, event, state['anchor_precision'])
        proposed_slots = 2 * torch.tanh(proposal[..., 4:12].reshape(b, t, 4, 2))
        proposed_strengths = torch.sigmoid(proposal[..., 12:20].reshape(b, t, 4, 2))
        updates = torch.stack([price_event | (difference[..., a:z] != 0).any(-1) for a,z in GROUPS]
                              + [torch.ones_like(event)], -1)
        slots = torch.stack([self.last_update(proposed_slots[:, :, c], updates[:, :, c], state['slots'][:, c])
                             for c in range(4)], 2)
        strengths = torch.stack([self.last_update(proposed_strengths[:, :, c], updates[:, :, c], state['strengths'][:, c])
                                 for c in range(4)], 2)
        precision_slots = 2 * strengths / (1 + strengths.sum(2, keepdim=True))
        precision = anchor_precision + precision_slots.sum(2)
        obs_a = anchor_precision / precision
        obs_b = (precision_slots * slots).sum(2) / precision
        carry = .5 * torch.sigmoid(self.bridge)
        a_prev = torch.cat((torch.zeros_like(obs_a[:, :1]), obs_a[:, :-1]), 1)
        # The first chunk row uses its carried belief directly, so no reconstruction
        # of prior-chunk coefficients or double application of the old anchor.
        b_prev = torch.cat((state['belief'][:, None], obs_b[:, :-1]), 1)
        carry_rows = carry.expand(b, t, 2)
        if fresh:
            carry_rows = torch.cat((torch.zeros_like(carry_rows[:, :1]), carry_rows[:, 1:]), 1)
        a = torch.where(event[..., None], carry_rows * a_prev, torch.ones_like(obs_a))
        v = torch.where(event[..., None], carry_rows * b_prev + (1 - carry_rows) * prior_mean, torch.zeros_like(obs_b))
        anchor = self.affine_scan(a, v, state['anchor'])
        belief = obs_a * anchor + obs_b
        output = p + .25 * torch.tanh(self.gate) * (belief - p.clamp(-2, 2))
        new_state = dict(previous=x[:, -1], anchor=anchor[:, -1], anchor_precision=anchor_precision[:, -1],
                         slots=slots[:, -1], strengths=strengths[:, -1], belief=belief[:, -1],
                         regime=regime[:, -1], age=age[:, -1])
        traces = dict(events=event, updates=updates, regime=regime, anchor=anchor,
                      slots=slots, precision=precision, belief=belief) if trace else {}
        return output, new_state, traces

    def numpy_engine(self, jit=False):
        return NumpyEngine(self, jit=jit)


def _array_step(x, h, p, s, ew, eb, pw, pb, bridge, gate, fm, fs, row_clock):
    # Independent inference implementation; state layout documented in MEMO.md.
    fresh = s[138] == 0
    diff = np.zeros(112, dtype=np.float32) if fresh else x - s[:112]
    price_event = fresh or np.any(diff[:22] != 0)
    event = row_clock or price_event
    changed1 = np.any(diff[52:104] != 0)
    s[137] = np.float32(0) if price_event else s[137] + np.float32(1)
    s[134] = np.float32(.99)*s[134] + np.float32(.01)*np.float32(np.any(diff[:22] != 0))
    s[135] = np.float32(.99)*s[135] + np.float32(.01)*np.float32(changed1)
    s[136] = np.float32(.99)*s[136] + np.float32(.01)*np.log1p(np.abs(diff[:22]).mean())
    context = np.empty(224+h.size+6, dtype=np.float32)
    context[:112], context[112:224] = x, diff
    context[:224] = np.clip((context[:224]-fm)/fs, np.float32(-8), np.float32(8))
    context[224:224+h.size] = h
    context[224+h.size:226+h.size] = np.clip(p,np.float32(-2),np.float32(2))
    context[226+h.size:229+h.size] = s[134:137]
    context[-1] = np.log1p(s[137])
    proposal = pw @ np.tanh(ew @ context + eb) + pb
    if event:
        for j in range(2):
            carry = np.float32(0) if fresh else np.float32(.5)/(np.float32(1)+np.exp(-bridge[j]))
            s[112+j] = carry*s[132+j] + (np.float32(1)-carry)*np.float32(2)*np.tanh(proposal[j])
            s[114+j] = np.float32(.25)+np.float32(.75)/(np.float32(1)+np.exp(-proposal[2+j]))
    for c in range(4):
        changed = True
        if c == 0:
            changed = np.any(diff[22:52] != 0)
        elif c == 1:
            changed = changed1
        elif c == 2:
            changed = np.any(diff[104:112] != 0)
        if price_event or changed:
            for j in range(2):
                k=2*c+j
                s[116+k]=np.float32(2)*np.tanh(proposal[4+k])
                s[124+k]=np.float32(1)/(np.float32(1)+np.exp(-proposal[12+k]))
    out = np.empty(2,dtype=np.float32)
    for j in range(2):
        strength_sum=np.float32(0)
        for c in range(4):
            strength_sum += s[124+2*c+j]
        numerator=s[114+j]*s[112+j]
        denominator=s[114+j]
        for c in range(4):
            precision=np.float32(2)*s[124+2*c+j]/(np.float32(1)+strength_sum)
            numerator+=precision*s[116+2*c+j]
            denominator+=precision
        s[132+j]=numerator/denominator
        out[j]=p[j]+np.float32(.25)*np.tanh(gate[j])*(s[132+j]-min(np.float32(2),max(np.float32(-2),p[j])))
    s[:112]=x
    s[138]=np.float32(1)
    return out


class NumpyEngine:
    def __init__(self, model, jit=False):
        def array(value):
            return np.ascontiguousarray(value.detach().cpu().numpy(), dtype=np.float32)
        self.weights = tuple(array(v) for v in (model.encoder.weight,model.encoder.bias,
            model.proposals.weight,model.proposals.bias,model.bridge,model.gate,
            model.feature_mean,model.feature_std))
        self.row_clock = model.transition_clock == "row"
        self.kernel = _array_step
        if jit:
            from numba import njit
            self.kernel = njit(cache=True, fastmath=False)(_array_step)
        self.reset()

    def reset(self):
        self.state = np.zeros(139, dtype=np.float32)

    def step(self, x, h, p):
        return self.kernel(x, h, p, self.state, *self.weights, self.row_clock)
