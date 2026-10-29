"""Matched blocked and interleaved TBPTT with complete current-weight prefix replay."""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch

from connectome.moments import distillation_targets
from connectome.train import detach, weighted_mse

ARMS = ("base", "refresh", "interleave")


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def epoch_batches(fit_ids, batch_size, rng):
    """The legacy sequence permutation followed by its complete-batch permutation."""
    _positive(batch_size, "batch size")
    ids = np.asarray(fit_ids)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < batch_size
            or (ids < 0).any() or len(np.unique(ids)) != len(ids)):
        raise ValueError("fitting IDs must be unique nonnegative integers with a complete batch")
    permutation = rng.permutation(ids)
    jobs = [permutation[start:start + batch_size]
            for start in range(0, len(permutation) - batch_size + 1, batch_size)]
    return [jobs[index] for index in rng.permutation(len(jobs))]


def chunk_schedule(n_batches, length, chunk, arm, pool_size=4):
    """Yield (batch, start, stop); interleaving includes an incomplete final pool."""
    for value, name in ((n_batches, "batch count"), (length, "length"),
                        (chunk, "chunk"), (pool_size, "pool size")):
        _positive(value, name)
    if arm not in ARMS:
        raise ValueError("unknown chunk-order arm")
    group = pool_size if arm == "interleave" else 1
    for first in range(0, n_batches, group):
        for start in range(0, length, chunk):
            for batch in range(first, min(first + group, n_batches)):
                yield batch, start, min(start + chunk, length)


def refresh_prefix(model, x, stop, chunk=1000):
    """Replay raw rows [0, stop), retaining feature history but no gradient graph."""
    _positive(chunk, "prefix chunk")
    if x.ndim != 3 or type(stop) is not int or stop < 0 or stop > x.shape[1]:
        raise ValueError("prefix stop must be within the raw sequence")
    state = None
    with torch.no_grad():
        for start in range(0, stop, chunk):
            _, state = model(x[:, start:min(start + chunk, stop)], state)
            state = detach(state, clone=True)
    return state


@dataclass(frozen=True)
class TrainingBatch:
    x: torch.Tensor
    y: torch.Tensor
    row_w: torch.Tensor
    target: torch.Tensor

    def validate(self):
        shape = self.x.shape[:2]
        if (self.x.ndim != 3 or self.x.shape[-1] != 112 or min(shape) < 1
                or self.y.shape != (*shape, 2) or self.target.shape != self.y.shape
                or self.row_w.shape != shape):
            raise ValueError("training tensors require aligned nonempty batch/time axes")
        tensors = (self.x, self.y, self.row_w, self.target)
        if any(value.device != self.x.device or value.dtype != torch.float32 for value in tensors):
            raise ValueError("training tensors must share a device and use float32")
        if any(value.requires_grad for value in tensors):
            raise ValueError("training data must not require gradients")


def make_batch(x, y, p3, packet, device):
    """Use the ordinary trainer's copies, target clipping and label-weighted P3 recipe."""
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    packet = packet.to(device, non_blocking=True)
    target, _ = distillation_targets(packet, y, 1., "label")
    row_w = (p3.to(device, non_blocking=True).float() + .05) ** 1.
    result = TrainingBatch(x, y, row_w, target)
    result.validate()
    return result


def make_optimizer(model, total_steps, lr=.002, wd=.0001, warmup_frac=.03):
    """The ordinary trainer's exact AdamW and warmup/cosine learning-rate sequence."""
    _positive(total_steps, "total steps")
    if (not all(math.isfinite(value) for value in (lr, wd, warmup_frac))
            or lr <= 0 or wd < 0 or not 0 <= warmup_frac <= 1):
        raise ValueError("invalid optimizer recipe")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(.9, .99))
    warm = max(1, int(total_steps * warmup_frac))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1., (step + 1) / warm)
        * .5 * (1 + math.cos(math.pi * min(1., step / total_steps))))
    return optimizer, scheduler


def _train_chunk(model, batch, start, stop, state, optimizer, scheduler, arm, warmup, prefix_chunk, clip):
    lo = max(0, warmup - start)
    supervised = lo < stop - start
    optimizer.zero_grad(set_to_none=True)
    if arm != "base" and supervised:
        state = refresh_prefix(model, batch.x, start, prefix_chunk)
    # BASE retains the legacy warmup forward, including its detached carried state.
    prediction, state = model(batch.x[:, start:stop], state)
    if not supervised:
        return detach(state), None
    loss = weighted_mse(prediction.float()[:, lo:], batch.y[:, start + lo:stop],
                        batch.row_w[:, start + lo:stop, None], batch.target[:, start + lo:stop])
    if not torch.isfinite(loss):
        raise ValueError("nonfinite chunk loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    if not torch.isfinite(norm):
        raise ValueError("nonfinite chunk gradient")
    used_lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    return detach(state), {"loss": loss.item(), "used_lr": used_lr}


def train_epoch(model, batches, optimizer, scheduler, *, arm, chunk=1000, warmup=99,
                prefix_chunk=1000, pool_size=4, clip=1., on_step=None):
    """Consume device batches lazily; at most one or four full batches remain resident.

    The optional callback receives scalar update receipts, never predictions or
    carried state. A new iterator and the next two permutations are needed each epoch.
    """
    if arm not in ARMS:
        raise ValueError("unknown chunk-order arm")
    for value, name in ((chunk, "chunk"), (prefix_chunk, "prefix chunk"), (pool_size, "pool size")):
        _positive(value, name)
    if type(warmup) is not int or warmup < 0 or not math.isfinite(clip) or clip <= 0:
        raise ValueError("warmup must be nonnegative and clipping finite and positive")
    model.train()
    iterator = iter(batches)
    group = pool_size if arm == "interleave" else 1
    totals = {"steps": 0, "batches": 0, "chunks": 0, "supervised_rows": 0, "prefix_rows": 0}
    loss_sum = 0.
    while pool := list(islice(iterator, group)):
        for batch in pool:
            batch.validate()
        length = pool[0].x.shape[1]
        if length <= warmup or any(batch.x.shape[1] != length for batch in pool):
            raise ValueError("each batch needs the same length with supervised rows")
        states = [None] * len(pool)
        for index, start, stop in chunk_schedule(len(pool), length, chunk, arm, pool_size):
            batch = pool[index]
            states[index], receipt = _train_chunk(model, batch, start, stop, states[index], optimizer,
                                                  scheduler, arm, warmup, prefix_chunk, clip)
            totals["chunks"] += 1
            if receipt is None:
                continue
            totals["steps"] += 1
            totals["supervised_rows"] += len(batch.x) * (stop - max(start, warmup))
            totals["prefix_rows"] += len(batch.x) * start if arm != "base" else 0
            loss_sum += receipt["loss"]
            if on_step is not None:
                on_step({**receipt, "step": totals["steps"], "batch": totals["batches"] + index,
                         "start": start, "stop": stop, "supervised_start": max(start, warmup)})
        totals["batches"] += len(pool)
        # Release the whole group before fetching another; avoid a transient eight-batch peak.
        del batch, states, pool
    if not totals["steps"]:
        raise ValueError("training epoch contains no supervised optimizer steps")
    return {**totals, "target_elements": 2 * totals["supervised_rows"],
            "train_loss": loss_sum / totals["steps"]}
