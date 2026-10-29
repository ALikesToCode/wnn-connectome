"""Measure stale recurrent state during the ordinary ENS6 training loop.

Replays use current weights and past inputs only. They never replace training
state, predictions or gradients. The final ordinary checkpoint is a control;
replay discrepancies on fitting data do not establish a deployable gain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from connectome import train
from connectome.model import SeqModel

_TRANSIENTS = ("aux_out", "hist_out", "lattice_feat")


class AuditLimit(Exception):
    """The requested complete training batches have finished."""


def subset_state(state, positions):
    """Copy selected sequences without retaining or mutating a training graph."""
    if state is None:
        return None
    features, recurrent = state
    features = tuple(v.detach().index_select(0, positions).clone() for v in features)
    recurrent = [tuple(v.detach().index_select(1, positions).clone() for v in h)
                 if isinstance(h, tuple) else h.detach().index_select(1, positions).clone()
                 for h in recurrent]
    return features, recurrent


@contextmanager
def passive_replay(model, device):
    """Preserve RNG, module modes and SeqModel's transient forward attributes."""
    modes = [(module, module.training) for module in model.modules()]
    missing = object()
    attrs = {name: getattr(model, name, missing) for name in _TRANSIENTS}
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            model.eval()
            yield
    finally:
        for module, mode in modes:
            module.training = mode
        for name, value in attrs.items():
            if value is missing:
                if hasattr(model, name):
                    delattr(model, name)
            else:
                setattr(model, name, value)


def replay_predictions(model, forward, history, current, carried, previous_entry,
                       *, entering_states=None, horizons=(1,)):
    """Replay a prefix or its last few chunks with one fixed parameter version.

    previous_entry is the historical state entering history[-1]. Thus the short
    replay retains older approximation error; it is not an exact reconstruction.
    Longer horizons need the historical entering state for every retained chunk.
    Inputs contain only the prefix preceding the current supervised chunk.
    """
    horizons = tuple(horizons)
    if any(not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("replay horizons must be positive integers")
    horizons = tuple(sorted({1, *horizons}))
    if entering_states is not None and len(entering_states) != len(history):
        raise ValueError("every retained chunk needs its own historical entering state")
    if entering_states is None and any(min(h, len(history)) > 1 for h in horizons):
        raise ValueError("multi-chunk replay requires historical entering states")
    with passive_replay(model, current.device):
        full = None
        for part in history:
            _, full = forward(model, part, full)
        outputs = {"carried": forward(model, current, carried)[0].detach(),
                   "full_prefix": forward(model, current, full)[0].detach()}
        for horizon in horizons:
            start = max(0, len(history) - horizon)
            state = None
            if history:
                state = previous_entry if entering_states is None else entering_states[start]
                for part in history[start:]:
                    _, state = forward(model, part, state)
            outputs[f"replay_{horizon}"] = forward(model, current, state)[0].detach()
        outputs["previous_chunk"] = outputs["replay_1"]
        return outputs


def differences(a, b, segment=100):
    d = (a - b).detach().float()
    return {"mae": float(d.abs().mean()), "rmse": float(d.square().mean().sqrt()),
            "max_abs": float(d.abs().max()),
            "segment_mae": [float(d[:, i:i + segment].abs().mean())
                            for i in range(0, d.shape[1], segment)]}


class ReplayAudit:
    """Observe real forward/loss/update calls without implementing a trainer."""

    def __init__(self, batches, chunks, sequences=8, max_batches=20, seed=20261029, horizons=(1, 2, 4, 8),
                 snapshot_updates=(), snapshot_dir=None):
        if sequences < 1 or max_batches < 1 or not batches or not chunks:
            raise ValueError("positive bounds and nonempty audit selections are required")
        if min(batches) < 0 or max(batches) >= max_batches or min(chunks) < 0:
            raise ValueError("audit batch/chunk indices are outside the bounds")
        if any(not isinstance(h, int) or h < 1 for h in horizons):
            raise ValueError("replay horizons must be positive integers")
        if any(not isinstance(step, int) or step < 0 for step in snapshot_updates):
            raise ValueError("snapshot updates must be nonnegative integers")
        if snapshot_updates and snapshot_dir is None:
            raise ValueError("requested snapshots need a destination directory")
        self.batches, self.chunks = set(batches), set(chunks)
        self.horizons = tuple(sorted({1, *horizons}))
        self.sequences, self.max_batches, self.seed = sequences, max_batches, seed
        self.batch, self.chunk, self.steps = -1, 0, 0
        self.history, self.entering_states, self.pending = [], [], None
        self.optimizer, self.last_update_learning_rates = None, None
        self.model = None
        self.snapshot_updates = set(snapshot_updates)
        self.snapshot_dir = None if snapshot_dir is None else Path(snapshot_dir)
        self.snapshots, self.snapshot_provenance = [], {}
        for step in self.snapshot_updates:
            path = self.snapshot_dir / f"step_{step:06d}.pt"
            if path.exists():
                raise FileExistsError(f"snapshot exists: {path}")
        self.records = []

    def capture_snapshot(self):
        """Save only explicitly requested model versions; never touch optimizer state."""
        if self.steps not in self.snapshot_updates or any(r["completed_updates"] == self.steps for r in self.snapshots):
            return
        if self.model is None:
            raise RuntimeError("cannot snapshot before observing the initialized training model")
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self.snapshot_dir / f"step_{self.steps:06d}.pt"
        provenance = {**self.snapshot_provenance, "completed_updates": self.steps,
                      "batch": self.batch, "completed_chunks_in_batch": self.chunk,
                      "phase": "initialized_after_feature_stats" if self.steps == 0 else "after_optimizer_update",
                      "before_scheduler_step": self.steps > 0,
                      "last_update_learning_rates": self.last_update_learning_rates}
        state = {name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()}
        with path.open("xb") as stream:
            torch.save({"config": self.model.cfg.to_json(), "state_dict": state,
                        "snapshot_provenance": provenance}, stream)
        self.snapshots.append({**provenance, "path": str(path.resolve()),
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def forward(self, original, model, x, state=None):
        if not model.training or not torch.is_grad_enabled():
            return original(model, x, state)
        if state is None:
            self.batch += 1
            if self.batch >= self.max_batches:
                raise AuditLimit
            self.chunk, self.history, self.entering_states = 0, [], []
            selected = np.random.default_rng(self.seed + self.batch).choice(
                len(x), min(len(x), self.sequences), replace=False)
            self.positions = torch.as_tensor(np.sort(selected), device=x.device)
        self.model = model
        if self.steps == 0:
            self.capture_snapshot()
        result = original(model, x, state)
        if self.batch in self.batches:
            current = x.detach().index_select(0, self.positions)
            incoming = subset_state(state, self.positions)
            if self.chunk in self.chunks:
                previous = self.entering_states[-1] if self.entering_states else None
                outputs = replay_predictions(model, original, self.history, current, incoming, previous,
                                             entering_states=self.entering_states, horizons=self.horizons)
                actual = result[0].detach().index_select(0, self.positions)
                record = {"batch": self.batch, "chunk": self.chunk, "optimizer_steps": self.steps,
                          "learning_rates": None if self.optimizer is None else
                          [float(group["lr"]) for group in self.optimizer.param_groups],
                          "last_update_learning_rates": self.last_update_learning_rates,
                          "prefix_rows": sum(part.shape[1] for part in self.history),
                          "sample_positions": self.positions.cpu().tolist(), "rows": current.shape[1],
                          "full_vs_carried": differences(outputs["full_prefix"], outputs["carried"]),
                          "previous_vs_carried": differences(outputs["previous_chunk"], outputs["carried"]),
                          "previous_vs_full": differences(outputs["previous_chunk"], outputs["full_prefix"]),
                          "subbatch_vs_training": differences(outputs["carried"], actual),
                          "horizon_vs_full": {str(h): differences(outputs[f"replay_{h}"], outputs["full_prefix"])
                                              for h in self.horizons},
                          "horizon_vs_carried": {str(h): differences(outputs[f"replay_{h}"], outputs["carried"])
                                                 for h in self.horizons}}
                outputs["training"] = actual
                self.pending = (record, outputs, self.positions)
            self.history.append(current)
            self.entering_states.append(incoming)
        self.chunk += 1
        return result

    def loss(self, original, pred, y, row_w=None, target=None, weight_y=None, normalizer=None):
        loss = original(pred, y, row_w, target, weight_y, normalizer)
        if self.pending is not None:
            record, outputs, positions = self.pending
            self.pending = None
            offset = record["rows"] - pred.shape[1]
            def pick(value):
                return None if value is None else value.detach().index_select(0, positions)

            yy, rw, tgt, wy = map(pick, (y, row_w, target, weight_y))
            with torch.no_grad():
                record["full_batch_training_loss"] = float(loss.detach())
                record["sample_distillation_mse"] = {
                    name: float(original(value[:, offset:], yy, rw, tgt, wy)) for name, value in outputs.items()}
                record["sample_label_mse"] = {
                    name: float(original(value[:, offset:], yy, rw)) for name, value in outputs.items()}
            self.records.append(record)
        return loss

    @contextmanager
    def installed(self):
        original_forward, original_loss, original_step = SeqModel.forward, train.weighted_mse, torch.optim.AdamW.step
        original_init = torch.optim.AdamW.__init__

        def initialize(optimizer, *args, **kwargs):
            original_init(optimizer, *args, **kwargs)
            self.optimizer = optimizer

        def forward(model, x, state=None):
            return self.forward(original_forward, model, x, state)

        def loss(*args, **kwargs):
            return self.loss(original_loss, *args, **kwargs)

        def step(optimizer, *args, **kwargs):
            self.last_update_learning_rates = [float(group["lr"]) for group in optimizer.param_groups]
            result = original_step(optimizer, *args, **kwargs)
            self.steps += 1
            self.capture_snapshot()
            return result

        with patch.object(SeqModel, "forward", forward), patch.object(train, "weighted_mse", loss), \
                patch.object(torch.optim.AdamW, "step", step), patch.object(torch.optim.AdamW, "__init__", initialize):
            yield


def recipe(name):
    """The production train-only recipe, including its full six-epoch schedule."""
    return ["connectome.train", "--name", str(name), "--hidden", "128", "--d-in", "128",
            "--layers", "2", "--epochs", "6", "--batch", "128", "--chunk", "1000",
            "--lr", "0.002", "--wd", "0.0001", "--warmup-frac", "0.03", "--clip", "1",
            "--loss", "mse", "--holdout", "400", "--seed", "0", "--row-weight", "1",
            "--row-floor", "0.05", "--p-name", "P3", "--distill", "ENS6",
            "--distill-alpha", "1", "--distill-weight", "label", "--mem-frac", "0.3", "--eval-every", "6"]


def summarize(records):
    """Equal-size sampled chunks; omit zero-prefix null controls from stage means."""
    def average(values):
        return float(np.mean(values))

    stages = []
    for batch in sorted({r["batch"] for r in records}):
        rows = [r for r in records if r["batch"] == batch and r["prefix_rows"] > 0]
        if not rows:
            continue
        full_mae = average([r["full_vs_carried"]["mae"] for r in rows])
        horizons = {}
        for h in rows[0]["horizon_vs_full"]:
            residual = average([r["horizon_vs_full"][h]["mae"] for r in rows])
            horizons[h] = {"mae_vs_full": residual,
                           "mae_fraction_of_carried_error": None if full_mae == 0 else residual / full_mae,
                           "tail100_mae_vs_full": average([r["horizon_vs_full"][h]["segment_mae"][-1] for r in rows])}
        stages.append({"batch": batch, "chunks": [r["chunk"] for r in rows],
                       "optimizer_steps": [r["optimizer_steps"] for r in rows],
                       "carried_mae_vs_full": full_mae, "horizons": horizons})
    return stages


def select_horizon(records, batches_per_epoch, material=1e-5, residual_limit=0.2):
    """Predeclared fitting-data gate; held-out metrics are not an input.

    A material epoch has median carry-vs-full RMSE above material. Choose the
    shortest horizon whose median residual RMSE is at most 20% of median carry
    error in every such epoch. Quantiles of per-observation ratios are separate
    diagnostics, excluding observations at or below the numerical-error floor.
    """
    epochs = []
    selected = None
    rows = [r for r in records if r["prefix_rows"] > 0]
    if batches_per_epoch and rows:
        horizons = sorted(rows[0]["horizon_vs_full"], key=int)
        for epoch in sorted({r["batch"] // batches_per_epoch for r in rows}):
            group = [r for r in rows if r["batch"] // batches_per_epoch == epoch]
            baseline = float(np.median([r["full_vs_carried"]["rmse"] for r in group]))
            comparisons = {}
            for h in horizons:
                residual = float(np.median([r["horizon_vs_full"][h]["rmse"] for r in group]))
                ratios = [r["horizon_vs_full"][h]["rmse"] / r["full_vs_carried"]["rmse"]
                          for r in group if r["full_vs_carried"]["rmse"] > material]
                comparisons[h] = {"median_rmse": residual,
                                  "ratio_of_median_rmses": None if baseline == 0 else residual / baseline,
                                  "median_residual_ratio": float(np.median(ratios)) if ratios else None,
                                  "p90_residual_ratio": float(np.quantile(ratios, .9)) if ratios else None}
            epochs.append({"epoch": epoch, "observations": len(group), "median_carried_rmse": baseline,
                           "material": baseline > material, "horizons": comparisons})
        eligible = [epoch for epoch in epochs if epoch["material"]]
        if eligible:
            selected = next((int(h) for h in horizons if all(
                epoch["horizons"][h]["ratio_of_median_rmses"] <= residual_limit for epoch in eligible)), None)
    return {"selected_horizon": selected, "material_rmse_threshold": material,
            "maximum_ratio_of_median_rmses": residual_limit, "epochs": epochs,
            "selection_data": "sampled fitting-sequence predictions only; no validation scores"}


def training_summary(directory):
    meta_path, log_path = directory / "meta.json", directory / "log.jsonl"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    log = [json.loads(line) for line in log_path.read_text().splitlines()] if log_path.exists() else []
    evaluations = [record for record in log if "valid_wp" in record]
    return {"planned_optimizer_steps": meta.get("optimizer_steps"),
            "batches_per_epoch": meta["n_train"] // meta["args"]["batch"] if meta else None,
            "epochs_completed": len(log), "final_checkpoint_control": evaluations[-1] if evaluations else None}


def hashes():
    root = Path(__file__).resolve().parents[1]
    paths = ["connectome/train.py", "connectome/model.py", "connectome/data.py",
             "scripts/state_replay_audit.py"]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-batches", type=int, default=474)
    ap.add_argument("--batches", type=int, nargs="+", default=[0, 19, 78, 157, 236, 315, 394, 473])
    ap.add_argument("--chunks", type=int, nargs="+", default=[0, 1, 5, 10, 19])
    ap.add_argument("--sequences", type=int, default=8)
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--snapshot-updates", type=int, nargs="*", default=[],
                    help="save these completed optimizer updates; 0 saves initialization after feature statistics")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("output exists; choose a new audit directory")
    try:
        observer = ReplayAudit(args.batches, args.chunks, args.sequences, args.max_batches, horizons=args.horizons,
                               snapshot_updates=args.snapshot_updates, snapshot_dir=args.out / "checkpoints")
    except ValueError as exc:
        ap.error(str(exc))
    args.out.mkdir(parents=True)
    torch.set_num_threads(2)
    argv = recipe(args.out.resolve() / "training")
    before, start, git_start = hashes(), time.time(), train.git_sha()
    observer.snapshot_provenance = {"git_start": git_start, "source_sha256": before, "trainer_argv": argv}
    status, failure = "training_finished", None
    try:
        with observer.installed(), patch.object(sys, "argv", argv):
            train.main()
    except AuditLimit:
        status = "batch_limit_reached"
    except BaseException as exc:
        status, failure = "training_failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        progress = training_summary(args.out / "training")
        git_end = train.git_sha()
        report = {"status": status, "failure": failure, "git": git_end,
                  "git_start": git_start, "git_end": git_end, "source_sha256": before,
                  "source_unchanged": before == hashes(), "trainer_argv": argv,
                  "audit_args": {**vars(args), "out": str(args.out)}, "sampling_seed": observer.seed,
                  "completed_optimizer_steps": observer.steps, "elapsed_seconds": time.time() - start,
                  "snapshots": observer.snapshots,
                  "snapshot_updates_missing": sorted(observer.snapshot_updates -
                                                     {r["completed_updates"] for r in observer.snapshots}),
                  "records": observer.records, "stage_summary": summarize(observer.records), **progress,
                  "horizon_selection": select_horizon(observer.records, progress["batches_per_epoch"]),
                  "limitations": [(f"Observed {observer.steps} optimizer updates and {progress['epochs_completed']} "
                                   "completed epochs; replay comparisons use sampled fitting sequences only."),
                                  "Any final checkpoint score is an ordinary-training control, not a replay benefit.",
                                  "Full-prefix replay holds current weights fixed and remains gradient-free.",
                                  "Bounded replay retains the historical state before its earliest replayed chunk.",
                                  "Sample losses normalize over sampled sequences, not the entire training batch.",
                                  "Replay predictions never enter training; no gradient comparison is performed."]}
        (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({key: report[key] for key in ("status", "completed_optimizer_steps", "elapsed_seconds")}),
              flush=True)


if __name__ == "__main__":
    main()
