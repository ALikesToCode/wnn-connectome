"""Train a SeqModel on whole sequences with truncated BPTT and carried state.

uv run python -m connectome.train --name gru128 --hidden 128 --d-in 128 --epochs 6
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from connectome.boundary_norm import validate_boundary_training
from connectome.causal_scale import load_scale_warmstart
from connectome.conditioning import InputConditioner, fit_input_whitening
from connectome.data import (
    ROOT,
    WARMUP,
    Prefetcher,
    Split,
    T,
    holdout_split,
    train_folds,
)
from connectome.event_aux import EventAux, event_labels, fit_event_axes
from connectome.feature_kd import fit_feature_kd
from connectome.input_interaction import validate_input_interaction
from connectome.input_prediction import (
    HORIZONS,
    InnovationStats,
    InputPredictionHead,
    eligible_bounds,
    innovation_targets,
    normalized_mse,
    validate_horizons,
)
from connectome.lattice import lattice_loss
from connectome.metric import evaluate
from connectome.min_gru import validate_min_gru_tau
from connectome.mixup import (
    LATTICE_Q,
    SequenceMixup,
    lattice_classes,
    mix_sequences,
    mixup_mse,
)
from connectome.model import ModelConfig, SeqModel
from connectome.moments import (
    DISTILL_WEIGHTS,
    distillation_targets,
    validate_distillation,
    validate_teacher_shape,
)
from connectome.objectives import weighted_histogram_loss
from connectome.online_teacher import load_teacher, teacher_outputs
from connectome.research_cohort import load_cohort_plan, validate_initializer
from connectome.state_replay import ChunkReplay, validate_state_replay

RUNS = Path(__file__).resolve().parents[1] / "runs"
# valid half B: never used by scripts/mask_model.py, so row-weighted runs are compared on it
VALID_B = np.sort(np.random.default_rng(123).permutation(1873)[1873 // 2:])


def detach(state, clone=False):
    def take(t):
        return t.detach().clone() if clone else t.detach()

    fstate, hs = state
    fstate = tuple(take(s) for s in fstate)
    out = []
    for h in hs:
        out.append(tuple(take(t) for t in h) if isinstance(h, tuple) else take(h))
    return fstate, out


def weighted_mse(pred, y, row_w=None, target=None, weight_y=None, normalizer=None):
    """Mean target-wise weighted MSE. Targets and weight sources can be independently overridden.

    By default, w = |clip(y)|, even when target supplies distillation predictions. weight_y permits
    testing the effect of reusing true-label magnitudes when fitting privileged teacher targets.
    normalizer optionally supplies the shared target-wise full-batch weight sums for microbatching.
    """
    yc = y.clamp(-2, 2)
    w = yc.abs() if weight_y is None else weight_y.clamp(-2, 2).abs()
    if row_w is not None:
        w = w * row_w
    tgt = yc if target is None else target
    denom = w.sum((0, 1)) if normalizer is None else normalizer
    return ((w * (pred - tgt) ** 2).sum((0, 1)) / denom.clamp_min(1e-6)).mean()


def backward_mse_microbatches(model, x, y, micro_batch, state=None, row_w=None, target=None, weight_y=None, lo=0):
    """Accumulate one full-batch chunk gradient; caller zeros/clips/steps once.

    Each target uses the SAME full-batch weight sum in every microbatch. Averaging
    independently normalized microbatch losses would optimize a different objective.
    State is detached/compacted at the same chunk boundary as ordinary truncated BPTT.
    No auxiliary/correlation losses, stochastic dropout, or mixed precision here.
    """
    if not isinstance(micro_batch, int) or micro_batch < 1 or lo < 0:
        raise ValueError("micro_batch must be positive and loss offset nonnegative")
    if x.shape[:2] != y.shape[:2] or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("microbatch inputs and labels need matching nonempty batch/time axes")
    count = math.ceil(len(x) / micro_batch)
    if state is None:
        state = [None] * count
    if len(state) != count:
        raise ValueError("microbatch state count does not match the batch")
    has_loss = lo < x.shape[1]
    normalizer = None
    if has_loss:
        w = y[:, lo:].clamp(-2, 2).abs() if weight_y is None else weight_y[:, lo:].clamp(-2, 2).abs()
        if row_w is not None:
            w = w * row_w[:, lo:]
        normalizer = w.sum((0, 1)).detach()
    total, next_state = y.new_zeros(()), []
    for i, a in enumerate(range(0, len(x), micro_batch)):
        b = min(a + micro_batch, len(x))
        with torch.set_grad_enabled(has_loss):
            pred, st = model(x[a:b], state[i])
            if has_loss:
                pred = pred if pred.dtype == torch.float64 else pred.float()
                loss = weighted_mse(pred[:, lo:], y[a:b, lo:],
                                    None if row_w is None else row_w[a:b, lo:],
                                    None if target is None else target[a:b, lo:],
                                    None if weight_y is None else weight_y[a:b, lo:], normalizer)
                loss.backward()
                total = total + loss.detach()
        # A final-row view otherwise retains an entire scan activation per microbatch.
        next_state.append(detach(st, clone=True))
    return (total if has_loss else None), next_state


def weighted_corr_loss(pred, y, row_w=None):
    """Negative weighted Pearson over the batch (weights |y|, times row_w (B, T, 1) if given)."""
    yc = y.clamp(-2, 2)
    p = pred.clamp(-2, 2)
    w = yc.abs() if row_w is None else yc.abs() * row_w
    W = w.sum((0, 1)).clamp_min(1e-6)
    my = (w * yc).sum((0, 1)) / W
    mp = (w * p).sum((0, 1)) / W
    cov = (w * (yc - my) * (p - mp)).sum((0, 1)) / W
    vy = (w * (yc - my) ** 2).sum((0, 1)) / W
    vp = (w * (p - mp) ** 2).sum((0, 1)) / W
    return -(cov / (vy * vp + 1e-12).sqrt()).mean()


@torch.no_grad()
def held_noise(x, std):
    """Add Gaussian noise that is redrawn only on rows where a column changes and held in between, so
    unchanged rows stay unchanged (event structure and diff features keep their meaning)."""
    out = torch.empty_like(x)
    t = torch.arange(x.shape[1], device=x.device, dtype=torch.int32).view(1, -1, 1)
    for b in range(0, len(x), 16):          # bounded memory: index tensors are as large as x
        xb = x[b:b + 16]
        chg = torch.ones_like(xb, dtype=torch.bool)
        chg[:, 1:] = xb[:, 1:] != xb[:, :-1]
        idx = torch.where(chg, t, torch.zeros_like(t)).cummax(1).values.long()
        out[b:b + 16] = xb + std * torch.randn_like(xb).gather(1, idx)
    return out


@torch.no_grad()
def densify(x, y, extras, rmax):
    """Event-density augmentation: per sequence, drop a random share r ~ U(0, rmax) of post-warm-up rows
    where no i0 price column changes, so the sequence looks like a period with denser i0 events. Targets
    only change on i0 price events, so every kept row keeps its own exact target. The shortened sequence is
    padded at the end with its last row and y = 0, which carries zero loss weight (w = |y|)."""
    B_, T_, _ = x.shape
    ev = torch.ones(B_, T_, dtype=torch.bool, device=x.device)
    ev[:, 1:] = (x[:, 1:, :22] != x[:, :-1, :22]).any(-1)
    ev[:, :WARMUP] = True
    keep = ev | (torch.rand(B_, T_, device=x.device) >= torch.rand(B_, 1, device=x.device) * rmax)
    xo, yo = x.clone(), torch.zeros_like(y)
    eo = [None if e is None else torch.zeros_like(e) for e in extras]
    for b in range(B_):
        idx = keep[b].nonzero().squeeze(1)
        n = len(idx)
        xo[b, :n] = x[b, idx]
        xo[b, n:] = x[b, idx[-1]]
        yo[b, :n] = y[b, idx]
        for e, o in zip(extras, eo):
            if e is not None:
                o[b, :n] = e[b, idx]
    return xo, yo, eo


@torch.no_grad()
def fit_feature_stats(model: SeqModel, split: Split, idx: np.ndarray, device):
    x = torch.from_numpy(split.batch(idx)[0]).to(device)
    fstate = model.init_feat_state(x[:, 0])
    n, s1, s2 = 0, 0.0, 0.0
    for s in range(0, T, 2000):
        f, fstate = model.features(x[:, s:s + 2000], fstate)
        f = f.reshape(-1, f.shape[-1]).double()
        n, s1, s2 = n + len(f), s1 + f.sum(0), s2 + (f * f).sum(0)
    mean = s1 / n
    var = (s2 - n * mean * mean) / (n - 1)
    model.feat_mean.copy_(mean.float())
    model.feat_std.copy_(var.clamp_min(0).sqrt().clamp_min(1e-4).float())


@torch.no_grad()
def fit_innovation_scale(model: SeqModel, split: Split, idx: np.ndarray, horizons, device):
    """Per-task RMS of the future input-window changes on the feature-statistics sequences."""
    stats = InnovationStats(112, horizons)
    x = torch.from_numpy(split.batch(idx)[0]).to(device)
    lo, hi = eligible_bounds(T, horizons, WARMUP)
    for s in range(lo, hi, 2000):
        stats.update(innovation_targets(x, s, min(s + 2000, hi), horizons))
    return stats.finalize(model.feat_std[:112].detach().cpu())["scale"].float().to(device)


def parse_distill_schedule(spec: str, epochs: int) -> list[str]:
    """'LA8:2,LA16:2,LA32:2' -> the cached teacher name for each epoch; the epochs must cover the run."""
    names = []
    for part in spec.split(","):
        name, _, n = (v.strip() for v in part.partition(":"))
        if not name or "/" in name or not n.isdigit() or int(n) < 1:
            raise ValueError(f"--distill-schedule entries are NAME:EPOCHS with EPOCHS >= 1, not {part!r}")
        names += [name] * int(n)
    if len(names) != epochs:
        raise ValueError(f"--distill-schedule covers {len(names)} epochs but --epochs is {epochs}")
    return names


def optimizer_step_count(source_sizes, batch, chunk, epochs, length, warmup):
    """Count complete per-source batches and chunks containing supervised rows."""
    if min(batch, chunk, epochs, length) < 1 or warmup < 0 or any(n < 0 for n in source_sizes):
        raise ValueError("invalid training schedule dimensions")
    chunks = math.ceil(length / chunk) - warmup // chunk if length > warmup else 0
    steps = epochs * sum(n // batch for n in source_sizes) * chunks
    if steps == 0:
        raise ValueError("training schedule contains no supervised optimizer steps")
    return steps


def make_optimizers(model, trained, args):
    """AdamW on every trained parameter, or Muon on the model's 2-D hidden weights (input projection and
    packed recurrent matrices, one block each) with AdamW on heads, biases and auxiliary modules."""
    if args.optimizer == "adamw":
        return [torch.optim.AdamW(trained, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))]
    ids = {id(p) for p in trained}
    matrices = [p for n, p in model.named_parameters() if id(p) in ids and p.ndim == 2 and "head" not in n]
    picked = {id(p) for p in matrices}
    rest = [p for p in trained if id(p) not in picked]
    return [torch.optim.Muon(matrices, lr=args.muon_lr or args.lr, weight_decay=args.wd,
                             adjust_lr_fn="match_rms_adamw"),
            torch.optim.AdamW(rest, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))]


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=RUNS.parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "none"


def save_resume(path: Path, state: dict):
    """Replace the resume checkpoint atomically, so a write cut short by preemption keeps the previous one."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--rnn", default="gru", choices=("gru", "lstm", "mingru", "hybrid"))
    ap.add_argument("--hybrid", default="", help="hybrid layer pattern over c (gated short conv), g (gated delta "
                    "rule), s (sliding-window attention), e.g. cgcscgcs; requires --rnn hybrid --layers 1")
    ap.add_argument("--hybrid-heads", type=int, default=4)
    ap.add_argument("--hybrid-window", type=int, default=256)
    ap.add_argument("--hybrid-conv", type=int, default=7)
    ap.add_argument("--hybrid-mlp", type=float, default=3.0)
    ap.add_argument("--min-gru-tau-max", type=float, default=0,
                    help="mingru only: initial retention times log-spaced from 2 to this value (0 = zero gate bias)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--d-in", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--in-act", default="silu")
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--head-hidden", type=int, default=0)
    ap.add_argument("--no-diff", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout on each RNN layer input (training only)")
    ap.add_argument("--in-squash", default="", choices=["", "asinh", "clip8"],
                    help="bound the standardized inputs (asinh or clip to +-8) before the input layer")
    ap.add_argument("--aug-scale", type=float, default=0.0, help="per-sequence, per-feature multiplicative jitter (std)")
    ap.add_argument("--aug-shift", type=float, default=0.0, help="per-sequence, per-feature additive jitter (std)")
    ap.add_argument("--dens-drop", type=float, default=0.0,
                    help="event-density augmentation on train sequences: drop up to this share of non-i0-event rows")
    ap.add_argument("--ema", default="", help="comma-separated EMA alphas, e.g. 0.1,0.01")
    ap.add_argument("--events", action="store_true", help="per-group change flags, log age since change, change rates")
    ap.add_argument("--anchor", action="store_true", help="add x minus its expanding within-sequence mean")
    ap.add_argument("--event-rnn", type=int, default=0, help="hidden size of a GRU branch stepped only on i0 price events")
    ap.add_argument("--instrument-memory", type=int, default=0,
                    help="width of each independent instrument GRU on its own raw values and differences")
    ap.add_argument("--instrument-clock", choices=("event", "row"), default="event",
                    help="step instrument memory on any own-group change, or every row as a matched control")
    ap.add_argument("--fe-xs", action="store_true", help="per-group mean, std, min, max across columns")
    ap.add_argument("--fe-vol", action="store_true", help="per-group log EMA of squared changes (realized volatility)")
    ap.add_argument("--fe-evd", action="store_true",
                    help="change since the last i0 price event (non-i0-price columns) and that event's i0 jump, held")
    ap.add_argument("--fe-ext", action="store_true", help="price columns minus running max / min, and the running range")
    ap.add_argument("--fe-ofi", action="store_true", help="22 ordinal queue-flow proxies from current/previous book rows")
    ap.add_argument("--seq-weight", default="",
                    help="resample train sequences each epoch by data/train/<NAME>_seqw.npy (scripts/period_weights.py)")
    ap.add_argument("--seq-weight-pow", type=float, default=1.0, help="temper the sequence weights: w ** pow")
    ap.add_argument("--aug-noise", type=float, default=0.0, help="Gaussian noise std added to raw inputs (training)")
    ap.add_argument("--aug-group-drop", type=float, default=0.0,
                    help="probability of zeroing each raw feature group of a training sequence")
    ap.add_argument("--in-mlp", type=int, default=0, help="hidden width of a 2-layer input encoder (0 = one Linear)")
    ap.add_argument("--input-interaction", choices=("", "bilinear", "additive"), default="",
                    help="experimental low-rank input residual and matched additive control; not yet exportable")
    ap.add_argument("--interaction-rank", type=int, default=0, help="positive width required by --input-interaction")
    ap.add_argument("--causal-scale", choices=("", "normalized", "unscaled"), default="",
                    help="fixed causal scale branch or its unscaled control; not yet exportable")
    ap.add_argument("--boundary-norm", choices=("", "affine", "layer"), default="",
                    help="fixed ordinary GRU128 input-boundary affine or channel normalization")
    ap.add_argument("--book-encoder", action="store_true", help="depth-convolutional book encoder (teacher-only export)")
    ap.add_argument("--hist-bins", type=int, default=0, help="bins per target in an HL-Gauss head")
    ap.add_argument("--hist-readout", action="store_true", help="predict histogram expectation instead of the point head")
    ap.add_argument("--hist-sigma", type=float, default=0.1)
    ap.add_argument("--hist-weight", type=float, default=0.3)
    ap.add_argument("--hist-target", choices=("label", "teacher"), default="label",
                    help="teacher uses the configured teacher/label mixture")
    ap.add_argument("--lattice-aux", choices=("", "joint", "independent"), default="",
                    help="training-only cross entropy over each sequence's exact label lattice")
    ap.add_argument("--lattice-weight", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="FP32 mingru MSE only: accumulate sequence microbatches with one full-batch normalizer")
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw",
                    help="muon: torch Muon (RMS matched to AdamW) on 2-D hidden weights, AdamW on the rest")
    ap.add_argument("--muon-lr", type=float, default=0.0, help="Muon learning rate; 0 uses --lr")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--loss", default="mse", help="mse | corr | both | histogram (requires --hist-readout)")
    ap.add_argument("--corr-weight", type=float, default=1.0)
    ap.add_argument("--weight-ema", type=float, default=0.0, help="Polyak decay per optimizer step")
    ap.add_argument("--input-whiten", action="store_true",
                    help="train-only block ZCA optimizer coordinates; ordinary checkpoint and inference")
    ap.add_argument("--input-whiten-floor", type=float, default=0.01,
                    help="minimum covariance eigenvalue as a fraction of the block maximum")
    ap.add_argument("--state-replay", type=int, default=0,
                    help="refresh carried state with this many consumed chunks after each update (plain FP32 GRU)")
    ap.add_argument("--holdout", type=int, default=400)
    ap.add_argument("--cohort-plan", default="", help="verified explicit train fit/holdout/reserved row partition")
    ap.add_argument("--train-on-valid", default="", help="add valid sequences to training: all | A | B")
    ap.add_argument("--valid-repeat", type=int, default=1, help="times each added valid sequence is seen per epoch")
    ap.add_argument("--max-train", type=int, default=0, help="limit training sequences (quick runs)")
    ap.add_argument("--bag-frac", type=float, default=0.0, help="train on a random fraction of train sequences")
    ap.add_argument("--bag-seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=0, help="cross-fitting: split train into this many folds")
    ap.add_argument("--fold", type=int, default=0, help="with --folds, leave this fold out of training")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--eval-batch", type=int, default=128, help="sequences per evaluation batch (memory only)")
    ap.add_argument("--eval-valid", type=int, default=0, help="valid sequences per epoch eval (0 = all)")
    ap.add_argument("--no-valid-eval", action="store_true", help="score only the train holdout, including at the final epoch")
    ap.add_argument("--amp", default="none", help="none | bf16 | fp16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--row-weight", type=float, default=0.0,
                    help="gamma: multiply loss weights by (P + row_floor)^gamma, P = predicted P(is_scored)")
    ap.add_argument("--row-floor", type=float, default=0.05)
    ap.add_argument("--p-name", default="P", help="row-weight file data/<split>/<name>.npy")
    ap.add_argument("--drop-cols", default="", help="raw feature columns to ignore, e.g. 104-111,52-103")
    ap.add_argument("--aux", default="", help="comma-separated target offsets for an auxiliary head, e.g. -200,-50,50,200")
    ap.add_argument("--aux-weight", type=float, default=0.3)
    ap.add_argument("--event-aux", action="store_true",
                    help="training-only next-price-event CE at 8/32/128 rows; first-batch gradient calibration")
    ap.add_argument("--event-aux-max", type=float, default=0.05,
                    help="upper clamp on the calibrated event-loss multiplier (aims at 20%% of the main gradient)")
    ap.add_argument("--input-aux", type=float, default=0.0,
                    help="weight of a training-only head on the top recurrent state that predicts future "
                         "input-window changes, trained jointly with the main loss")
    ap.add_argument("--input-aux-horizons", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--seq-mixup", action="store_true",
                    help="30%% of train batches: same-lattice sequence mixup, Beta(0.2,0.2), original label weights")
    ap.add_argument("--distill", default="", help="teacher prediction file data/<split>/<name>.npy")
    ap.add_argument("--distill-alpha", type=float, default=0.5, help="target = a * teacher + (1 - a) * y")
    ap.add_argument("--distill-weight", choices=DISTILL_WEIGHTS, default="label",
                    help="MSE weight source; moments needs a four-channel packet and alpha 1")
    ap.add_argument("--distill-alpha-valid", type=float, default=-1.0,
                    help="distill alpha for valid sequences in training (default: same as --distill-alpha)")
    ap.add_argument("--distill-schedule", default="",
                    help="cached teacher curriculum switched at epoch boundaries, e.g. LA8:2,LA16:2,LA32:2 "
                         "(epochs sum to --epochs; replaces --distill)")
    ap.add_argument("--online-teacher", default="",
                    help="frozen scripts/tcn_teacher.py checkpoint run on every training batch after augmentation")
    ap.add_argument("--distill-online", action="store_true",
                    help="distill from the online teacher's outputs instead of a cached --distill file")
    ap.add_argument("--teacher-chunk", type=int, default=16, help="sequences per online teacher forward pass")
    ap.add_argument("--feat-kd-dim", type=int, default=0,
                    help="training-only head: fit K whitened PCA components of the online teacher's penultimate "
                         "features from the student's top recurrent output at the same row")
    ap.add_argument("--feat-kd-weight", type=float, default=None,
                    help="weight of the feature distillation loss (required with --feat-kd-dim)")
    ap.add_argument("--valid-true-mask", action="store_true",
                    help="for valid sequences in training, weight rows by the true is_scored mask instead of P")
    ap.add_argument("--init", default="", help="start from this checkpoint's weights and feature stats (fine-tuning)")
    ap.add_argument("--freeze", default="", help="comma-separated parameter-name prefixes to keep fixed, e.g. rnns")
    ap.add_argument("--no-train-data", action="store_true", help="train only on the --train-on-valid sequences")
    ap.add_argument("--mem-frac", type=float, default=0.0, help="cap this process's share of GPU memory")
    ap.add_argument("--resume-every", type=int, default=0,
                    help="save runs/NAME/resume.pt every N batches and after each epoch, and continue from it "
                         "when it exists (preemptible machines)")
    args = ap.parse_args()
    try:
        validate_boundary_training(args)
    except ValueError as e:
        ap.error(str(e))
    if args.cohort_plan and (args.train_on_valid or args.max_train or args.bag_frac or args.folds or args.no_train_data):
        ap.error("--cohort-plan cannot combine with --train-on-valid, --max-train, --bag-frac, --folds or --no-train-data")
    if args.causal_scale and (args.amp != "none" or args.input_whiten or args.event_aux or args.feat_kd_dim):
        ap.error("--causal-scale supports FP32 without whitening or auxiliary hooks")
    if args.state_replay < 0 or (args.state_replay and (args.micro_batch or args.event_aux
                                                       or args.feat_kd_dim or args.amp != "none")):
        ap.error("--state-replay needs a nonnegative chunk count and FP32 without microbatches or auxiliary hooks")
    if (args.instrument_memory < 0 or (not args.instrument_memory and args.instrument_clock != "event")
            or (args.instrument_memory and (args.rnn != "gru" or args.no_diff or args.event_rnn or args.drop_cols))):
        ap.error("--instrument-memory needs GRU with differences, no --event-rnn/--drop-cols; "
                 "--instrument-clock requires a positive memory width")
    if args.seq_mixup and (args.loss != "mse" or args.distill_weight != "label" or args.micro_batch
                           or args.event_aux or args.aux or args.feat_kd_dim or args.hist_bins or args.online_teacher
                           or args.dens_drop or args.aug_noise or args.aug_scale or args.aug_shift
                           or args.aug_group_drop or args.no_train_data):
        ap.error("--seq-mixup requires label-weighted MSE on train data without other auxiliary heads, "
                 "microbatching, input augmentation or online teachers; added valid sequences stay unmixed")
    if args.event_aux and (args.rnn != "gru" or not args.d_in or args.loss != "mse" or args.micro_batch
                           or args.aux or args.feat_kd_dim or args.hist_bins or args.dropout or args.freeze
                           or args.train_on_valid or args.no_train_data or args.dens_drop or args.aug_noise
                           or args.aug_scale or args.aug_shift or args.aug_group_drop or args.online_teacher):
        ap.error("--event-aux requires train-only GRU MSE with an input projection, without other auxiliary "
                 "heads, freezing, microbatching, dropout, input augmentation or online teachers")
    if args.lattice_aux and (args.micro_batch or args.seq_mixup or args.dens_drop or args.loss == "histogram"
                             or not args.lattice_weight > 0 or not math.isfinite(args.lattice_weight)):
        ap.error("--lattice-aux needs a finite positive --lattice-weight, without microbatching, mixup, "
                 "density dropping or the histogram loss")
    try:
        args.input_aux_horizons = validate_horizons(int(h) for h in args.input_aux_horizons.split(","))
    except ValueError as e:
        ap.error(f"--input-aux-horizons: {e}")
    if not (math.isfinite(args.input_aux) and args.input_aux >= 0) or (
            args.input_aux and (args.micro_batch or args.rnn not in ("gru", "lstm") or args.head_hidden)):
        ap.error("--input-aux needs a finite nonnegative weight, a GRU/LSTM with a linear head and no microbatches")
    if args.optimizer == "muon" and args.input_whiten:
        ap.error("--optimizer muon cannot combine with --input-whiten")
    if args.resume_every < 0 or (args.resume_every and (args.feat_kd_dim or args.event_aux or args.seq_mixup
                                                         or args.state_replay or args.input_aux
                                                         or args.input_whiten)):
        ap.error("--resume-every needs a nonnegative count and saves no feature-KD, event or input-prediction "
                 "heads, mixup, replay or whitening state")
    if args.micro_batch < 0 or args.micro_batch > args.batch:
        ap.error("--micro-batch must be between 0 and --batch")
    if args.micro_batch and (args.rnn != "mingru" or args.loss != "mse" or args.amp != "none"
                             or args.aux or args.hist_bins or args.hist_readout or args.dropout):
        ap.error("--micro-batch supports FP32 mingru MSE without auxiliary heads or dropout")
    try:
        validate_min_gru_tau(args.rnn, args.min_gru_tau_max)
        validate_input_interaction(args.input_interaction, args.interaction_rank, args.d_in,
                                   {"in_mlp": args.in_mlp, "book_encoder": args.book_encoder,
                                    "drop_cols": args.drop_cols})
        validate_distillation(args.distill_weight, args.distill or args.distill_online or args.distill_schedule,
                              args.distill_alpha, args.distill_alpha_valid)
        schedule = parse_distill_schedule(args.distill_schedule, args.epochs) if args.distill_schedule else None
    except ValueError as e:
        ap.error(str(e))
    cohort = None
    if args.cohort_plan:
        try:
            n_train = np.load(ROOT / "train/X.npy", mmap_mode="r", allow_pickle=False).shape[0]
            cohort = load_cohort_plan(args.cohort_plan, n_train=n_train, seq_ix_path=ROOT / "train/seq_ix.npy",
                                      chain_path=RUNS / "probes/chain_ids_m2.npy")
            if len(cohort.reserved_ids) and not args.no_valid_eval:
                raise ValueError("a reserved confirmation cohort requires --no-valid-eval")
        except (ValueError, OSError) as e:
            ap.error(str(e))
    if schedule and (args.distill or args.distill_online):
        ap.error("--distill-schedule replaces --distill and --distill-online")
    for name in dict.fromkeys(schedule or []):
        for split_name in ("train", "valid"):
            if not (ROOT / split_name / f"{name}.npy").is_file():
                ap.error(f"--distill-schedule teacher file missing: data/{split_name}/{name}.npy")
    if args.distill_online and (not args.online_teacher or args.distill):
        ap.error("--distill-online requires --online-teacher and replaces --distill")
    if args.online_teacher and not (args.distill_online or args.feat_kd_dim):
        ap.error("--online-teacher needs a consumer: --distill-online or --feat-kd-dim")
    if args.online_teacher and not Path(args.online_teacher).is_file():
        ap.error(f"--online-teacher checkpoint not found: {args.online_teacher}")
    if args.teacher_chunk < 1:
        ap.error("--teacher-chunk must be positive")
    if args.distill_online and args.distill_weight == "moments":
        ap.error("--distill-weight moments needs a four-channel cached packet; the online TCN gives two outputs")
    if args.feat_kd_weight is not None and not args.feat_kd_dim:
        ap.error("--feat-kd-weight requires --feat-kd-dim")
    if args.feat_kd_dim < 0 or (args.feat_kd_dim and (args.feat_kd_weight is None or args.feat_kd_weight < 0
                                                      or not math.isfinite(args.feat_kd_weight))):
        ap.error("--feat-kd-dim needs a positive K and a finite nonnegative --feat-kd-weight")
    if args.feat_kd_dim and not args.online_teacher:
        ap.error("--feat-kd-dim requires --online-teacher")
    if args.feat_kd_dim and (args.micro_batch or args.hist_bins or args.hist_readout or args.loss == "histogram"):
        ap.error("--feat-kd-dim does not support --micro-batch or histogram heads")
    if args.distill_weight == "moments" and args.loss != "mse":
        ap.error("--distill-weight moments requires --loss mse")
    if args.hist_target == "teacher" and args.hist_bins and not (args.distill or args.distill_online or schedule):
        ap.error("--hist-target teacher requires a teacher")
    if args.hist_bins and (args.hist_bins < 2 or args.hist_sigma <= 0 or not math.isfinite(args.hist_sigma)):
        ap.error("histogram head needs at least two bins and a finite positive sigma")
    if args.hist_readout and args.hist_bins < 2:
        ap.error("--hist-readout requires at least two histogram bins")
    if args.loss == "histogram" and not args.hist_readout:
        ap.error("--loss histogram requires --hist-readout")
    if args.loss == "histogram" and args.distill_weight != "label":
        ap.error("histogram loss uses true-label magnitude weights, not --distill-weight")
    if args.book_encoder and (args.no_diff or not args.d_in):
        ap.error("--book-encoder requires first differences and an input projection")
    if args.fe_ofi and args.drop_cols:
        ap.error("--fe-ofi does not support --drop-cols; derived features would bypass the column mask")
    aux_offsets = [int(v) for v in args.aux.split(",")] if args.aux else []
    drop_cols = []
    for part in filter(None, args.drop_cols.split(",")):
        a, _, b = part.partition("-")
        drop_cols += list(range(int(a), int(b or a) + 1))
    cfg_values = {
        "feat_diff": not args.no_diff,
        "ema_alphas": tuple(float(a) for a in args.ema.split(",") if a),
        "d_in": args.d_in, "in_act": args.in_act, "rnn": args.rnn, "hidden": args.hidden,
        "layers": args.layers, "residual": args.residual, "head_hidden": args.head_hidden,
        "extra": {k: v for k, v in (("dropout", args.dropout), ("in_squash", args.in_squash), ("aux", len(aux_offsets)), ("drop_cols", drop_cols),
                                 ("events", args.events), ("anchor", args.anchor), ("in_mlp", args.in_mlp),
                                 ("input_interaction", args.input_interaction), ("interaction_rank", args.interaction_rank),
                                 ("causal_scale", args.causal_scale),
                                 ("boundary_norm", args.boundary_norm),
                                 ("event_rnn", args.event_rnn), ("instrument_memory", args.instrument_memory),
                                 ("instrument_clock", args.instrument_clock if args.instrument_memory else ""),
                                 ("fe_xs", args.fe_xs), ("fe_vol", args.fe_vol),
                                 ("fe_evd", args.fe_evd), ("fe_ext", args.fe_ext), ("fe_ofi", args.fe_ofi),
                                 ("book_encoder", args.book_encoder), ("hist_bins", args.hist_bins),
                                 ("hist_readout", args.hist_readout), ("min_gru_tau_max", args.min_gru_tau_max),
                                 ("lattice_aux", args.lattice_aux), ("hybrid", args.hybrid))
               if v or (k == "min_gru_tau_max" and args.rnn == "mingru")},
    }
    if args.rnn == "hybrid":
        cfg_values["extra"].update(hybrid_heads=args.hybrid_heads, hybrid_window=args.hybrid_window,
                                   hybrid_conv=args.hybrid_conv, hybrid_mlp=args.hybrid_mlp)
    try:
        cfg = ModelConfig(**cfg_values)
        validate_state_replay(cfg, args.state_replay)
    except ValueError as e:
        ap.error(str(e))
    mem_frac = args.mem_frac or float(os.environ.get("CONNECTOME_MEM_FRAC", "0"))
    if mem_frac:
        torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    teacher = load_teacher(args.online_teacher, device) if args.online_teacher else None
    if args.feat_kd_dim > (teacher.head1.out_channels if teacher is not None else 0):
        ap.error("--feat-kd-dim cannot exceed the teacher's feature width")
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    model = SeqModel(cfg).to(device)
    replay = ChunkReplay(model, args.state_replay) if args.state_replay else None
    n_params = sum(p.numel() for p in model.parameters())

    t_name = args.distill or (schedule[0] if schedule else None)
    train, valid = Split("train", args.p_name, t_name), Split("valid", args.p_name, t_name)
    if t_name:
        for name in dict.fromkeys(schedule or [t_name]):
            for split in (train, valid):
                split.set_teacher(name)
                validate_teacher_shape(split.Ta.shape, split.Y.shape, args.distill_weight)
    tr_idx, ho_idx = ((cohort.fit_ids, cohort.holdout_ids) if cohort is not None
                      else holdout_split(train.n, args.holdout, seed=0))
    if args.max_train:
        tr_idx = tr_idx[:args.max_train]
    if args.bag_frac:
        rb = np.random.default_rng(1000 + args.bag_seed)
        tr_idx = np.sort(rb.choice(tr_idx, int(len(tr_idx) * args.bag_frac), replace=False))
    if args.folds:      # merge the fold models with scripts/oof_teacher.py
        tr_idx = np.setdiff1d(tr_idx, train_folds(train.n, args.folds, args.holdout)[args.fold])
    sources = [] if args.no_train_data else [(train, tr_idx)]
    seq_w = np.load(ROOT / "train" / f"{args.seq_weight}_seqw.npy") ** args.seq_weight_pow if args.seq_weight else None
    if args.train_on_valid:
        vi = {"all": np.arange(valid.n), "B": VALID_B}.get(args.train_on_valid,
                                                           np.setdiff1d(np.arange(valid.n), VALID_B))
        sources.append((valid, np.tile(vi, args.valid_repeat)))
    if args.init:
        initial = torch.load(args.init, weights_only=False, map_location=device)
        if cohort is not None:
            validate_initializer(initial, cohort=cohort, config=cfg)
        init_state = initial["state_dict"]
        if not hasattr(model, "lattice_heads") and not hasattr(model, "causal_scale"):
            # training-only heads of a lattice-auxiliary base are not part of the predictor
            init_state = {k: v for k, v in init_state.items() if not k.startswith("lattice_heads.")}
        if hasattr(model, "causal_scale"):
            load_scale_warmstart(model, init_state, initial.get("config"))
        else:
            model.load_state_dict(init_state)
    else:
        fit_feature_stats(model, train, tr_idx[:48], device)
    conditioning, conditioning_meta = None, {}
    if args.input_whiten:
        basis, fit = fit_input_whitening(model, train, tr_idx, args.input_whiten_floor)
        conditioning = InputConditioner(model.inp, basis)
        conditioning_meta = {"input_whitening": fit}
        np.save(out / "input_whitening.npy", basis)
    kd, kd_meta = None, {}
    event, event_meta = None, {}
    inp_aux = None
    if args.input_aux:
        inp_scale = fit_innovation_scale(model, train, tr_idx[:48], args.input_aux_horizons, device)
        inp_aux = InputPredictionHead(cfg.hidden, horizons=args.input_aux_horizons).to(device)
        inp_lo, inp_hi = eligible_bounds(T, args.input_aux_horizons, WARMUP)
    if args.event_aux:
        axes, fit = fit_event_axes(train, tr_idx)
        with torch.random.fork_rng(devices=[]):
            event = EventAux(cfg.hidden, args.event_aux_max).to(device)
        event_meta = {"event_aux": {"axes": axes.tolist(), "fit": fit}}
    if args.feat_kd_dim:
        # the new head draws its initial weights from a fork, so the student's seeded stream is unchanged
        with torch.random.fork_rng(devices=[]):
            kd, explained = fit_feature_kd(teacher, train, tr_idx[:48], args.feat_kd_dim, cfg.hidden, device,
                                           args.teacher_chunk)
        kd_meta = dict(feat_kd_explained=explained)
        print(f"feature KD: {args.feat_kd_dim} whitened components explain {explained:.3f} of teacher variance",
              flush=True)

    lattice_cls = {}
    if args.lattice_aux:
        # per-sequence label lattice, derived from each split's own training labels (connectome/mixup.py)
        for split, idx in sources:
            lattice_cls[id(split)] = lattice_classes(split.Y, np.unique(idx))
    mixup, mix_meta = None, {}
    if args.seq_mixup:
        classes = lattice_classes(train.Y, tr_idx)
        mixup = SequenceMixup(args.seed)
        mix_meta = {"seq_mixup": {"q": LATTICE_Q.tolist(), "probability": 0.3, "beta": 0.2,
                                  "class_counts": np.bincount(classes[tr_idx], minlength=4).tolist(),
                                  "added_valid": "unmixed"}}

    for name, prm in model.named_parameters():
        if any(name.startswith(f) for f in filter(None, args.freeze.split(","))):
            prm.requires_grad_(False)
    rng = np.random.default_rng(args.seed)
    n_seq = sum(len(i) for _, i in sources)
    total_steps = optimizer_step_count([len(i) for _, i in sources], args.batch, args.chunk,
                                       args.epochs, T, WARMUP)
    trained = [p for p in model.parameters() if p.requires_grad] + ([] if kd is None else list(kd.parameters()))
    if conditioning is not None:
        if any(model.inp.weight is p for p in trained):
            trained = conditioning.optimizer_parameters(trained)
        else:
            raise ValueError("input whitening cannot freeze the input projection")
    if event is not None:
        trained += list(event.parameters())
    if inp_aux is not None:
        trained += list(inp_aux.parameters())
    opts = make_optimizers(model, trained, args)
    warm = max(1, int(total_steps * args.warmup_frac))
    scheds = [torch.optim.lr_scheduler.LambdaLR(
        o, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
        for o in opts]
    ema_model = copy.deepcopy(model).eval() if args.weight_ema else None
    if kd is not None:
        kd.attach(model)   # after the EMA copy, which would otherwise copy the hook
    if inp_aux is not None:
        inp_aux.attach(model, freeze_output=False)
    if event is not None:
        event.attach(model)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp)

    meta = dict(args=vars(args), config=json.loads(cfg.to_json()), params=n_params, git=git_sha(),
                n_train=int(n_seq), optimizer_steps=total_steps, holdout=ho_idx.tolist()[:10],
                **kd_meta, **event_meta, **mix_meta,
                **conditioning_meta)
    if cohort is not None:
        meta["research_cohort"] = cohort.receipt
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log = open(out / "log.jsonl", "a")
    print(f"{args.name}: {n_params} params, {n_seq} train seqs, {total_steps} steps", flush=True)

    step = 0
    best = -1.0
    run_loss, n_loss = 0.0, 0
    start_epoch, start_bi = 0, 0
    resume_path = out / "resume.pt"

    def checkpoint(epoch, bi, rng_state):
        # rng_state is the generator at the start of `epoch`: resuming redraws that epoch's batch order
        save_resume(resume_path, {
            "model": model.state_dict(), "opts": [o.state_dict() for o in opts],
            "scheds": [sc.state_dict() for sc in scheds],
            "ema": None if ema_model is None else ema_model.state_dict(),
            "rng": rng_state, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "epoch": epoch, "bi": bi, "step": step, "best": best, "run_loss": run_loss, "n_loss": n_loss})

    if args.resume_every and resume_path.exists():
        res = torch.load(resume_path, weights_only=False, map_location=device)
        model.load_state_dict(res["model"])
        for o, sd in zip(opts, res["opts"]):
            o.load_state_dict(sd)
        for sc, sd in zip(scheds, res["scheds"]):
            sc.load_state_dict(sd)
        if ema_model is not None:
            ema_model.load_state_dict(res["ema"])
        rng.bit_generator.state = res["rng"]
        torch.set_rng_state(res["torch_rng"].cpu())
        torch.cuda.set_rng_state(res["cuda_rng"].cpu())
        start_epoch, start_bi, step, best = res["epoch"], res["bi"], res["step"], res["best"]
        print(f"resumed at epoch {start_epoch} batch {start_bi} (step {step})", flush=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_rng = rng.bit_generator.state
        skip = start_bi if epoch == start_epoch else 0
        if schedule:
            for split in (train, valid):
                split.set_teacher(schedule[epoch])
        jobs = []
        for split, idx in sources:
            perm = rng.permutation(idx)
            if seq_w is not None and split is train:
                pw_ = seq_w[idx] / seq_w[idx].sum()
                perm = rng.choice(idx, size=len(idx), replace=True, p=pw_)
            jobs += [(split, perm[i:i + args.batch]) for i in range(0, len(perm) - args.batch + 1, args.batch)]
        order = rng.permutation(len(jobs))
        t0 = time.time()
        run_loss, n_loss = (res["run_loss"], res["n_loss"]) if skip else (0.0, 0)
        run_kd = 0.0
        run_event = 0.0
        mixed_batches = 0
        # one prefetcher per split, interleaved in a random order
        per_split = {}
        for j in order[skip:]:
            per_split.setdefault(id(jobs[j][0]), (jobs[j][0], []))[1].append(jobs[j][1])
        use_p = args.row_weight > 0
        use_t = bool(t_name)
        has_t = use_t or args.distill_online
        iters = {k: iter(Prefetcher(s, b, with_p=use_p, with_t=use_t, reuse=True)) for k, (s, b) in per_split.items()}
        seq_order = [id(jobs[j][0]) for j in order]
        for bi, key in enumerate(seq_order):
            if bi < skip:
                continue
            x, y, mtrue, *extra = next(iters[key])
            pw = extra[:1] if use_p else []
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            weight_y = None
            al = args.distill_alpha
            if args.distill_alpha_valid >= 0 and per_split[key][0] is valid:
                al = args.distill_alpha_valid
            if use_t:
                packet = extra[-1].to(device, non_blocking=True)
                tgt_all, weight_y = distillation_targets(packet, y, al, args.distill_weight)
            if args.aug_noise and per_split[key][0] is train:
                x = held_noise(x, args.aug_noise)
            if args.aug_group_drop and per_split[key][0] is train:
                # whole raw groups (i0 trades, i1 book, i1 trades, a0-a7) vanish for a sequence; the i0 book
                # stays, since it defines the event clock
                for a, b in ((44, 52), (52, 96), (96, 104), (104, 112)):
                    keep = (torch.rand(x.shape[0], 1, 1, device=device) >= args.aug_group_drop).to(x.dtype)
                    x[..., a:b] = x[..., a:b] * keep
            if args.aug_scale or args.aug_shift:
                # simulate regime shifts: each sequence gets its own affine distortion of every feature
                B_, _, D_ = x.shape
                a = 1 + args.aug_scale * torch.randn(B_, 1, D_, device=device)
                b = args.aug_shift * torch.randn(B_, 1, D_, device=device)
                x = x * a + b
            if use_p:
                pr = pw[0].to(device, non_blocking=True).float()
                if args.valid_true_mask and per_split[key][0] is valid:
                    pr = mtrue.to(device, non_blocking=True).float()
                rw = (pr + args.row_floor) ** args.row_weight
            kept = None
            if args.dens_drop and per_split[key][0] is train:
                # kept marks the rows densify did not pad; online teacher weights must vanish on padding too
                x, y, (rw_, tgt_, weight_y, kept) = densify(
                    x, y, [rw if use_p else None, tgt_all if use_t else None, weight_y,
                           torch.ones_like(y[..., 0]) if teacher is not None else None], args.dens_drop)
                rw = rw_ if use_p else None
                tgt_all = tgt_ if use_t else None
            if teacher is not None:
                packet, kd_tgt = teacher_outputs(teacher, x, args.teacher_chunk, None if kd is None else kd.project)
                if kd is not None:
                    # the main loss's row weights without the |y| factor; padded rows carry none
                    kd_rw = rw if use_p else torch.ones_like(y[..., 0])
                    kd_rw = kd_rw if kept is None else kd_rw * kept
                if args.distill_online:
                    tgt_all, weight_y = distillation_targets(packet, y, al, args.distill_weight)
                    if kept is not None and weight_y is not None:
                        weight_y = weight_y * kept[..., None]
            if event is not None:
                labels = event_labels(x, axes)
                if event.weight is None:
                    event.calibrate(model, x, labels, args.chunk, weighted_mse, y,
                                    rw[..., None] if use_p else None, tgt_all if has_t else None,
                                    weight_y, amp_dtype)
                    meta["event_aux"]["calibration"] = event.calibration
                    (out / "meta.json").write_text(json.dumps(meta, indent=1))
                    print(f"event auxiliary calibration: {json.dumps(event.calibration)}", flush=True)
            mixed = None
            if mixup is not None and per_split[key][0] is train:
                # Split.batch sorts its indices before reading; match that exact tensor order.
                idx = np.sort(jobs[order[bi]][1])
                plan = mixup.plan(classes[idx])
                if plan is not None:
                    x, target, weight = mix_sequences(x, y, tgt_all if has_t else None,
                                                     rw[..., None] if use_p else None, *plan)
                    mixed = (target, weight)
                    mixed_batches += 1
            state = None
            if replay is not None:
                replay.reset()
            for s in range(0, T, args.chunk):
                xc, yc = x[:, s:s + args.chunk], y[:, s:s + args.chunk]
                if replay is not None:
                    replay.remember(xc, state)
                lo = max(0, WARMUP - s)
                for o in opts:
                    o.zero_grad(set_to_none=True)
                if args.micro_batch:
                    loss, state = backward_mse_microbatches(
                        model, xc, yc, args.micro_batch, state,
                        rw[:, s:s + args.chunk, None] if use_p else None,
                        tgt_all[:, s:s + args.chunk] if has_t else None,
                        weight_y[:, s:s + args.chunk] if weight_y is not None else None, lo)
                    if loss is None:
                        continue
                else:
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                        pred, state = model(xc, state)
                    pred = pred.float()
                    if lo >= xc.shape[1]:
                        state = detach(state)
                        continue
                    p, yy = pred[:, lo:], yc[:, lo:]
                    rwc = rw[:, s + lo:s + args.chunk, None] if use_p else None
                    tgt = tgt_all[:, s + lo:s + args.chunk] if has_t else None
                    wy = weight_y[:, s + lo:s + args.chunk] if weight_y is not None else None
                    if args.loss == "histogram":
                        htgt = tgt if args.hist_target == "teacher" else None
                        loss = weighted_histogram_loss(model.hist_out[:, lo:], yy, rwc, htgt, args.hist_sigma)
                    elif mixed is not None:
                        target, weight = mixed
                        loss = mixup_mse(p, target[:, s + lo:s + args.chunk], weight[:, s + lo:s + args.chunk])
                    elif args.loss == "mse":
                        loss = weighted_mse(p, yy, rwc, tgt, wy)
                    elif args.loss == "corr":
                        loss = weighted_corr_loss(p, yy, rwc)
                    else:
                        # mse as configured (row weights, teacher targets) plus a weighted Pearson term on the labels
                        loss = (weighted_mse(p, yy, rwc, tgt, wy)
                                + args.corr_weight * weighted_corr_loss(p, yy, rwc))
                    if args.hist_bins and args.loss != "histogram":
                        htgt = tgt if args.hist_target == "teacher" else None
                        loss = loss + args.hist_weight * weighted_histogram_loss(
                            model.hist_out[:, lo:], yy, rwc, htgt, args.hist_sigma)
                    if args.lattice_aux:
                        lat_split, lat_idx = jobs[order[bi]]
                        # Split.batch sorts its indices before reading; match that exact tensor order.
                        cls = torch.from_numpy(lattice_cls[id(lat_split)][np.sort(lat_idx)].astype(np.int64)).to(device)
                        loss = loss + args.lattice_weight * lattice_loss(
                            model.lattice_heads, args.lattice_aux, model.lattice_feat[:, lo:], yy, cls, rwc)
                    if kd is not None:
                        kd_loss = kd.loss(kd_tgt[:, s + lo:s + args.chunk], kd_rw[:, s + lo:s + args.chunk, None], lo)
                        loss = loss + args.feat_kd_weight * kd_loss
                        run_kd += kd_loss.item()
                    if aux_offsets:
                        t_idx = torch.arange(s + lo, s + xc.shape[1], device=device)
                        aux = model.aux_out[:, lo:].float()
                        aux_losses = []
                        for k, h in enumerate(aux_offsets):
                            j = t_idx + h
                            ok = ((j >= 0) & (j < T)).float().view(1, -1, 1)
                            ys = y[:, j.clamp(0, T - 1)]
                            aux_losses.append(weighted_mse(aux[..., 2 * k:2 * k + 2], ys, ok.expand(len(ys), -1, 1)))
                        loss = loss + args.aux_weight * torch.stack(aux_losses).mean()
                    if event is not None:
                        event_loss = event.loss(labels[:, s + lo:s + args.chunk], lo)
                        loss = loss + event.weight * event_loss
                        run_event += event_loss.item()
                    if inp_aux is not None:
                        a, b = max(s + lo, inp_lo), min(s + xc.shape[1], inp_hi)
                        if a < b:
                            loss = loss + args.input_aux * normalized_mse(
                                inp_aux.predict(a - s, b - s),
                                innovation_targets(x, a, b, args.input_aux_horizons), inp_scale)
                        inp_aux.clear()
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                if kd is not None:
                    torch.nn.utils.clip_grad_norm_(kd.parameters(), args.clip)
                if event is not None:
                    torch.nn.utils.clip_grad_norm_(event.parameters(), args.clip)
                if inp_aux is not None:
                    torch.nn.utils.clip_grad_norm_(inp_aux.parameters(), args.clip)
                if conditioning is not None:
                    conditioning.prepare_gradient()
                for o in opts:
                    o.step()
                if conditioning is not None:
                    conditioning.synchronize()
                for sc in scheds:
                    sc.step()
                step += 1
                if ema_model is not None:
                    with torch.no_grad():
                        d = min(args.weight_ema, (1 + step) / (10 + step))
                        for pe, pm in zip(ema_model.parameters(), model.parameters()):
                            pe.lerp_(pm, 1 - d)
                if not args.micro_batch:
                    state = detach(state)
                if replay is not None and s + xc.shape[1] < T:
                    state = replay.refresh()
                run_loss += loss.item()
                n_loss += 1
            if bi % 10 == 0:
                print(f"ep {epoch} batch {bi}/{len(seq_order)} loss {run_loss / max(1, n_loss):.5f} "
                      f"lr {scheds[-1].get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            if args.resume_every and (bi + 1) % args.resume_every == 0:
                checkpoint(epoch, bi + 1, epoch_rng)
        for it in iters.values():
            next(it, None)  # finish each prefetcher so its last pinned batch goes back to the free list
        rec = dict(epoch=epoch, train_loss=run_loss / max(1, n_loss), secs=time.time() - t0)
        if schedule:
            rec["teacher"] = schedule[epoch]
        if kd is not None:
            rec["feat_kd_loss"] = run_kd / max(1, n_loss)
        if event is not None:
            rec.update(event_aux_loss=run_event / max(1, n_loss), event_aux_weight=event.weight)
        if mixup is not None:
            rec["mixup_batches"] = mixed_batches
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            for tag, m in [("", model)] + ([("ema_", ema_model)] if ema_model is not None else []):
                if not args.no_valid_eval:
                    vidx = np.arange(valid.n) if not args.eval_valid else np.arange(args.eval_valid)
                    rv = evaluate(m, valid, vidx, device, subsets={"B": VALID_B}, batch=args.eval_batch)
                    rec.update({f"{tag}valid_wp": rv["wp_mask"], f"{tag}valid_B": rv.get("wp_mask_B"), f"{tag}valid_all": rv["wp_all"],
                                f"{tag}valid_B_all": rv.get("wp_all_B"),
                                f"{tag}valid_t0": rv["t0_mask"], f"{tag}valid_t1": rv["t1_mask"]})
                rh = evaluate(m, train, ho_idx, device, batch=args.eval_batch)
                rec[f"{tag}hold_all"] = rh["wp_all"]
            key = "hold_all" if args.no_valid_eval else ("valid_B" if args.train_on_valid == "A" else "valid_wp")
            score = (max(rec[key], rec.get("ema_" + key, -1)) if args.no_valid_eval
                     else max(rec.get(key) or -1, rec.get("ema_" + key) or -1))
            # the training-only head and whitening basis sit beside, never inside, the SeqModel state
            side = {} if kd is None else {"feat_kd": {"dim": args.feat_kd_dim, "weight": args.feat_kd_weight,
                                                      "state_dict": kd.state_dict()}}
            if cohort is not None:
                side["research_cohort"] = cohort.receipt
            for tag, m in [("", model)] + ([("ema_", ema_model)] if ema_model is not None else []):
                torch.save({"config": cfg.to_json(), "state_dict": m.state_dict(), **side}, out / f"{tag}last.pt")
            if score > best:
                best = score
                ema_better = (rec.get("ema_" + key, -1) > rec[key] if args.no_valid_eval
                              else (rec.get("ema_" + key) or -1) > (rec.get(key) or -1))
                use = ema_model if ema_better else model
                torch.save({"config": cfg.to_json(), "state_dict": use.state_dict(), "rec": rec, **side},
                           out / "best.pt")
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if args.resume_every:
            checkpoint(epoch + 1, 0, rng.bit_generator.state)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
