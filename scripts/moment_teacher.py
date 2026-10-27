"""Privileged ordinary-density TCN teacher; never export/submit this model.

Train with row-weighted Gaussian-bin CE, NOT |Y|-weighted CE. Decode midpoint
moments into float16 (N,T,4) packets [T0,T1,A0,A1]. Midpoint quadrature and Gaussian
smoothing bias both moments (notably A near zero); see connectome.moments for the
nested-context assumptions and the minibatch-normalization caveat.

From the repository root:
    python -m scripts.moment_teacher --name moment_la16 --epochs 2
    python -m scripts.moment_teacher --name moment_la16 --epochs 0 --write-teacher MOM16

Fresh training refuses existing run directories. Write-only reloads architecture,
normalization and decoding settings from best.pt; incompatible explicit options
are rejected. Published data targets are never replaced. Valid is published first,
train last, so train's presence implies valid is complete. A partial publication
requires a new packet name; no existing packet is removed. Predictions are streamed
through reusable pinned batches into temporary memmaps, not concatenated in RAM.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

from connectome.data import ROOT, WARMUP, Prefetcher, Split, T, holdout_split
from connectome.metric import score
from connectome.moments import density_loss, histogram_packet
from connectome.train import RUNS, git_sha
from scripts.tcn_teacher import TCN

FORMAT = "moment-teacher-v1"
DEFAULT_CONFIG = {"channels": 128, "kernel": 3, "levels": 10, "stacks": 1, "lookahead": 16,
                      "hist_bins": 64, "hist_sigma": 0.1}
TRAIN_DEFAULTS = {"lr": 1e-3, "wd": 1e-4, "p_name": "P3", "row_floor": 0.05, "seed": 0}


class MomentTCN(TCN):
    """Legacy raw+diff TCN trunk, shifted causal padding, two distribution heads."""

    def __init__(self, channels=128, kernel=3, dilations=tuple(2 ** i for i in range(10)),
                 nf=224, lookahead=16, hist_bins=64):
        if hist_bins < 2 or lookahead < 0:
            raise ValueError("need at least two bins and nonnegative lookahead")
        super().__init__(channels, kernel, dilations, nf, center=False, lookahead=lookahead)
        self.hist_bins = hist_bins
        self.head2 = nn.Conv1d(channels, 2 * hist_bins, 1)

    def forward(self, x):
        if self.lookahead > x.shape[1]:
            raise ValueError("lookahead cannot exceed the input sequence length")
        logits = super().forward(x)
        return logits.reshape(*logits.shape[:2], 2, self.hist_bins)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    # None distinguishes an explicit incompatible override from a saved nondefault.
    for key, default in DEFAULT_CONFIG.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(default), default=None,
                        help=f"training default: {default}; saved config on write-only reload")
    for key, default in TRAIN_DEFAULTS.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(default), default=None)
    ap.add_argument("--epochs", type=int, default=5, help="0: reload best.pt; requires --write-teacher")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, choices=(1, 2), default=2)
    ap.add_argument("--write-teacher", default="")
    return ap


def simple_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("run/packet names must be simple basenames (letters, digits, _ or -)")


def resolve_config(args, saved=None):
    if saved is not None and set(saved) != set(DEFAULT_CONFIG):
        raise ValueError("incompatible moment-teacher checkpoint config")
    cfg = {}
    for key, default in DEFAULT_CONFIG.items():
        requested = getattr(args, key)
        if saved is not None and requested is not None and requested != saved[key]:
            raise ValueError(f"write-only --{key.replace('_', '-')} disagrees with checkpoint")
        cfg[key] = (saved[key] if saved is not None else default) if requested is None else requested
    for key in ("channels", "kernel", "levels", "stacks", "hist_bins", "lookahead"):
        if type(cfg[key]) is not int or cfg[key] < (0 if key == "lookahead" else 1):
            raise ValueError(f"invalid {key}")
    if cfg["hist_bins"] < 2 or not 0 <= cfg["lookahead"] < T:
        raise ValueError("need bins >= 2 and lookahead within the sequence")
    if not math.isfinite(cfg["hist_sigma"]) or cfg["hist_sigma"] <= 0:
        raise ValueError("hist-sigma must be finite and positive")
    return cfg


def make_model(cfg):
    dilations = tuple(2 ** i for i in range(cfg["levels"])) * cfg["stacks"]
    return MomentTCN(cfg["channels"], cfg["kernel"], dilations,
                     lookahead=cfg["lookahead"], hist_bins=cfg["hist_bins"])


def load_checkpoint(path, args):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != FORMAT:
        raise ValueError("not a compatible ordinary-density moment-teacher checkpoint")
    cfg = resolve_config(args, ck["config"])
    for key in TRAIN_DEFAULTS:
        requested = getattr(args, key)
        if requested is not None and requested != ck["provenance"]["args"][key]:
            raise ValueError(f"write-only --{key.replace('_', '-')} disagrees with checkpoint")
    model = make_model(cfg)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model, ck


@contextmanager
def reusable_batches(split, batches, with_p=False):
    """Exhaust even on consumer failure, returning the last async batch to the pool.

    Do not zip a shorter iterator against Prefetcher: that can strand its final
    yielded batch. Prefetcher synchronizes async host copies before each recycle.
    """
    it = iter(Prefetcher(split, batches, with_p=with_p, reuse=True))
    try:
        yield it
    finally:
        for _ in it:
            pass


@contextmanager
@torch.no_grad()
def prediction_file(model, split, directory, dev, batch=16):
    """A complete temporary float16 packet, deleted on exit (including failures)."""
    fd, name = tempfile.mkstemp(prefix=".moment-", suffix=".npy", dir=directory)
    os.close(fd)
    path = Path(name)
    mm = None
    was_training = model.training
    try:
        steps = split.X.shape[1]
        mm = np.lib.format.open_memmap(path, "w+", np.float16, (split.n, steps, 4))
        model.eval()
        batches = [np.arange(i, min(i + batch, split.n)) for i in range(0, split.n, batch)]
        pos = 0
        with reusable_batches(split, batches) as it:
            for x, _, _ in it:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    logits = model(x.to(dev, non_blocking=True))
                packet = histogram_packet(logits)
                if packet.shape != (len(x), steps, 4):
                    raise ValueError("teacher output does not match split sequence shape")
                mm[pos:pos + len(x)] = packet.cpu().numpy().astype(np.float16)
                pos += len(x)
        if pos != split.n:
            raise ValueError("incomplete teacher prediction stream")
        mm.flush()
        mm._mmap.close()
        mm = None
        yield path
    finally:
        if mm is not None:
            mm._mmap.close()
        model.train(was_training)
        path.unlink(missing_ok=True)


def target_paths(name, root=ROOT):
    simple_name(name)
    paths = [root / split / f"{name}.npy" for split in ("valid", "train")]
    for path in paths:
        # lexists also refuses dangling symlinks; link() below closes the TOCTOU gap.
        if os.path.lexists(path):
            raise FileExistsError(path)
    return paths


def write_teacher(model, train, valid, name, dev, batch=16, root=ROOT):
    paths = target_paths(name, root)
    for split, path in zip((valid, train), paths):
        with prediction_file(model, split, path.parent, dev, batch) as tmp:
            # Same filesystem, atomic publication, and never replaces an existing name.
            os.link(tmp, path)
        print(f"{path}: teacher packet written", flush=True)


def evaluate(model, valid, directory, dev, batch=16):
    with prediction_file(model, valid, directory, dev, batch) as path:
        packet = np.load(path, mmap_mode="r")
        try:
            # score streams blocks; neither the full packet nor a B subset is copied.
            return score(packet[..., :2], valid.Y, valid.M, block=batch)
        finally:
            packet._mmap.close()


@torch.no_grad()
def fit_stats(model, train, idx, dev):
    # Deliberately match tcn_teacher's unshifted raw+diff normalization sample.
    x = torch.from_numpy(train.batch(idx[:48])[0]).to(dev)
    diff = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)
    f = torch.cat([x, diff], -1).reshape(-1, 224).double()
    model.feat_mean.copy_(f.mean(0).float())
    model.feat_std.copy_(f.std(0).clamp_min(1e-4).float())


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        simple_name(args.name)
        if args.epochs < 0 or args.batch < 1:
            raise ValueError("epochs must be nonnegative and batch positive")
        if not args.epochs and not args.write_teacher:
            raise ValueError("--epochs 0 requires --write-teacher")
        if args.write_teacher:
            target_paths(args.write_teacher)
        out = RUNS / args.name
        if args.epochs:
            if out.exists():
                raise FileExistsError(f"training requires a fresh run directory: {out}")
            cfg = resolve_config(args)
            for key, default in TRAIN_DEFAULTS.items():
                if getattr(args, key) is None:
                    setattr(args, key, default)
            if (not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.wd) or args.wd < 0
                    or not math.isfinite(args.row_floor) or args.row_floor < 0 or args.seed < 0):
                raise ValueError("invalid optimizer, row-floor or seed")
        else:
            # Resolve/reject all decoding overrides before initializing CUDA or data.
            model, ck = load_checkpoint(out / "best.pt", args)
            cfg = ck["config"]
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        ap.error(str(e))

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)
    mem_frac = float(os.environ.get("CONNECTOME_MEM_FRAC", "0"))
    if mem_frac:
        torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")

    if args.epochs:
        torch.manual_seed(args.seed)
        model = make_model(cfg).to(dev)
        train, valid = Split("train", args.p_name), Split("valid", args.p_name)
        if train.Pa is None:
            raise ValueError(f"training requires row probabilities {args.p_name}")
        tr_idx, ho_idx = holdout_split(train.n, 400, seed=0)
        if len(tr_idx) < args.batch:
            raise ValueError("not enough fitting sequences after the fixed 400-sequence holdout")
        fit_stats(model, train, tr_idx, dev)
        provenance = {"args": vars(args), "git": git_sha(), "torch": str(torch.__version__),
                          "holdout": {"n": 400, "seed": 0, "indices": ho_idx.tolist()},
                          "normalization_indices": tr_idx[:48].tolist(),
                          "train_shape": list(train.X.shape), "valid_shape": list(valid.X.shape),
                          "objective": "ordinary-density Gaussian-bin CE; row weights only",
                          "packet": "float16 [T0,T1,A0,A1]; midpoint/Gaussian-smoothed moments"}
        n_params = sum(p.numel() for p in model.parameters())
        out.mkdir(parents=True, exist_ok=False)
        (out / "meta.json").write_text(json.dumps({"format": FORMAT, "config": cfg, "provenance": provenance,
                                                     "params": n_params}, indent=1))
        print(f"{args.name}: {n_params} params; future bound {cfg['lookahead']}; row-only density CE", flush=True)
        rng = np.random.default_rng(args.seed)
        total = args.epochs * (len(tr_idx) // args.batch)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
        warm = max(1, int(0.03 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        best = -math.inf
        with (out / "log.jsonl").open("x") as log:
            for ep in range(args.epochs):
                model.train()
                perm = rng.permutation(tr_idx)
                batches = [perm[i:i + args.batch] for i in range(0, len(perm) - args.batch + 1, args.batch)]
                t0, run, n = time.time(), 0.0, 0
                with reusable_batches(train, batches, with_p=True) as it:
                    for bi, (x, y, _, p) in enumerate(it):
                        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                        rw = (p.to(dev, non_blocking=True).float() + args.row_floor)[:, WARMUP:, None]
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(x)
                        loss = density_loss(logits[:, WARMUP:], y[:, WARMUP:], rw, cfg["hist_sigma"])
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite density loss")
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        run += loss.item()
                        n += 1
                        if bi % 50 == 0:
                            print(f"ep {ep} batch {bi}/{len(batches)} loss {run / n:.5f} "
                                  f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
                metrics = evaluate(model, valid, out, dev, args.batch)
                rec = {"epoch": ep, "train_loss": run / n, "secs": time.time() - t0,
                           "valid_wp": metrics["wp_mask"], "valid_t0": metrics["t0_mask"], "valid_t1": metrics["t1_mask"]}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if rec["valid_wp"] > best:
                    best = rec["valid_wp"]
                    torch.save({"format": FORMAT, "config": cfg, "state_dict": model.state_dict(),
                                    "provenance": provenance, "rec": rec}, out / "best.pt")
        if args.write_teacher:
            model, ck = load_checkpoint(out / "best.pt", args)
    if args.write_teacher:
        p_name = ck["provenance"]["args"]["p_name"]
        train, valid = Split("train", p_name), Split("valid", p_name)
        write_teacher(model.to(dev), train, valid, args.write_teacher, dev, args.batch)


if __name__ == "__main__":
    main()
