"""Declared lineage and access guards for retrospective nested experiments.

The guard checks declared inputs and files; it is not an operating-system data
sandbox. Trainers must use its fit partitions and the final-evaluation callback.
Known-chain separation cannot undo earlier research exposure to these data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from connectome.data import WARMUP
from connectome.metric import _wp_from_moments

FIT_ROLES = ("teacher", "student", "p3", "adaptation", "readout", "normalization", "calibration")
ARTIFACT_ROLES = (*FIT_ROLES, "teacher_targets")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def file_sha256(path):
    """Hash without loading a large teacher-target array into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _ids(values, n, *, empty=False):
    result = tuple(values)
    _require((empty or bool(result)) and all(type(i) is int and 0 <= i < n for i in result),
             "invalid sequence indices")
    _require(result == tuple(sorted(set(result))), "indices must be sorted and unique")
    return result


@dataclass(frozen=True)
class InnerFold:
    fit_ids: tuple[int, ...]
    selection_ids: tuple[int, ...]


@dataclass(frozen=True)
class FoldPlan:
    """Global sequence indices in a supplied complete recording-chain mapping."""

    chain_ids: tuple[int, ...]
    outer_ids: tuple[int, ...]
    inner_folds: tuple[InnerFold, ...]

    def __post_init__(self):
        n = len(self.chain_ids)
        _require(type(self.chain_ids) is tuple and type(self.outer_ids) is tuple
                 and type(self.inner_folds) is tuple and all(isinstance(f, InnerFold) for f in self.inner_folds),
                 "fold partitions must be immutable tuples")
        _require(n > 0 and all(type(c) is int and c >= 0 for c in self.chain_ids),
                 "invalid complete chain mapping")
        outer = _ids(self.outer_ids, n)
        outer_chains = {self.chain_ids[i] for i in outer}
        _require(set(outer) == {i for i, c in enumerate(self.chain_ids) if c in outer_chains},
                 "outer partition splits a recording chain")
        dev = set(range(n)) - set(outer)
        _require(bool(dev) and len(self.inner_folds) >= 2, "need development data and two inner folds")
        seen = set()
        for fold in self.inner_folds:
            _require(type(fold.fit_ids) is tuple and type(fold.selection_ids) is tuple,
                     "inner partitions must be immutable tuples")
            fit, selection = set(_ids(fold.fit_ids, n)), set(_ids(fold.selection_ids, n))
            _require(fit.isdisjoint(selection) and fit | selection == dev,
                     "inner partition must cover development only")
            fit_chains = {self.chain_ids[i] for i in fit}
            select_chains = {self.chain_ids[i] for i in selection}
            _require(fit_chains.isdisjoint(select_chains), "inner partition splits a recording chain")
            _require(seen.isdisjoint(selection), "inner selection folds overlap")
            seen.update(selection)
        _require(seen == dev, "inner selection folds must cover development")

    @property
    def fit_ids(self):
        outer = set(self.outer_ids)
        return tuple(i for i in range(len(self.chain_ids)) if i not in outer)

    @property
    def sha256(self):
        return _digest(asdict(self))


def make_nested_plans(chain_ids, *, outer_folds=2, inner_folds=2, seed=0):
    """Partition whole chains deterministically, never using labels or masks."""
    chains = np.asarray(chain_ids)
    _require(chains.ndim == 1 and chains.dtype.kind in "iu" and (chains >= 0).all(),
             "invalid complete chain mapping")
    _require(type(outer_folds) is int and outer_folds >= 2
             and type(inner_folds) is int and inner_folds >= 2, "need at least 2x2 folds")
    rng = np.random.default_rng(seed)
    groups = np.array_split(rng.permutation(np.unique(chains)), outer_folds)
    _require(all(len(g) for g in groups), "too few outer chains")
    plans = []
    for group in groups:
        outer = tuple(np.flatnonzero(np.isin(chains, group)).tolist())
        development = np.setdiff1d(np.unique(chains), group)
        selections = np.array_split(rng.permutation(development), inner_folds)
        _require(all(len(s) for s in selections), "too few inner chains")
        folds = tuple(InnerFold(
            tuple(np.flatnonzero(np.isin(chains, np.setdiff1d(development, s))).tolist()),
            tuple(np.flatnonzero(np.isin(chains, s)).tolist())) for s in selections)
        plans.append(FoldPlan(tuple(chains.tolist()), outer, folds))
    return tuple(plans)


@dataclass(frozen=True)
class FrozenRecipe:
    """Canonical JSON copy prevents callers from changing a nested recipe dict."""

    json: str

    @classmethod
    def create(cls, recipe):
        _require(isinstance(recipe, dict), "recipe must be a mapping")
        return cls(_canonical(recipe))

    def __post_init__(self):
        recipe = json.loads(self.json)
        _require(isinstance(recipe, dict), "recipe must be a mapping")
        stages = recipe.get("stages")
        _require(isinstance(stages, dict) and set(stages) == set(FIT_ROLES)
                 and all(v in ("fit", "disabled") for v in stages.values()),
                 "recipe must explicitly declare every fitting role")
        _require(stages["student"] == "fit", "recipe requires a student")
        _require(recipe.get("checkpoint_policy") == "fixed_final",
                 "final checkpoint policy must be fixed_final")
        _require(self.json == _canonical(recipe), "recipe must be canonical JSON")

    @property
    def sha256(self):
        return hashlib.sha256(self.json.encode()).hexdigest()

    @property
    def required_roles(self):
        return tuple(role for role, mode in json.loads(self.json)["stages"].items() if mode == "fit")


@dataclass(frozen=True)
class Artifact:
    name: str
    role: str
    path: str
    sha256: str
    recipe_sha256: str
    fold_sha256: str
    fit_ids: tuple[int, ...]
    input_ids: tuple[int, ...] = ()
    parents: tuple[tuple[str, str], ...] = ()
    selection: str = "fixed_final"
    selection_ids: tuple[int, ...] = ()

    def __post_init__(self):
        _require(all(type(v) is tuple for v in (self.fit_ids, self.input_ids, self.parents, self.selection_ids)),
                 "artifact partitions and parents must be immutable tuples")
        _require(all(type(p) is tuple and len(p) == 2 for p in self.parents), "invalid ancestor declarations")
        for digest in (self.sha256, self.recipe_sha256, self.fold_sha256, *(p[1] for p in self.parents)):
            _require(type(digest) is str and len(digest) == 64
                     and all(c in "0123456789abcdef" for c in digest), "invalid artifact hash")

    @classmethod
    def create(cls, name, role, path, *, plan, recipe, fit_ids=(), input_ids=(),
               parents=(), selection="fixed_final", selection_ids=()):
        path = Path(path).resolve()
        return cls(name, role, str(path), file_sha256(path), recipe.sha256, plan.sha256,
                   tuple(fit_ids), tuple(input_ids), tuple(parents), selection, tuple(selection_ids))


@dataclass(frozen=True)
class MetricMoments:
    """Six global float64 sums per target; fold correlations are never averaged."""

    sums: tuple[tuple[float, ...], ...]
    rows: int

    def __post_init__(self):
        value = np.asarray(self.sums)
        _require(type(self.sums) is tuple and all(type(row) is tuple for row in self.sums)
                 and value.shape == (6, 2) and np.isfinite(value).all()
                 and type(self.rows) is int and self.rows >= 0, "invalid metric moments")

    @classmethod
    def from_predictions(cls, y, prediction, true_mask, *, warmup=WARMUP):
        y, prediction, true_mask = map(np.asarray, (y, prediction, true_mask))
        _require(y.ndim == 3 and y.shape[-1] == 2 and prediction.shape == y.shape,
                 "need labels and predictions shaped (N,T,2)")
        _require(true_mask.shape == y.shape[:2] and true_mask.dtype == np.bool_,
                 "final metric requires a boolean true scored mask")
        _require(type(warmup) is int and 0 <= warmup < y.shape[1], "invalid warmup")
        mask = true_mask.copy()
        mask[:, :warmup] = False
        y, prediction = y[mask], prediction[mask]
        _require(np.isfinite(y).all() and np.isfinite(prediction).all(), "nonfinite scored values")
        y = np.clip(y.astype(np.float32), -2, 2).astype(np.float64)
        prediction = np.clip(prediction.astype(np.float32), -2, 2).astype(np.float64)
        w = np.abs(y)
        sums = np.stack([w.sum(0), (w * y).sum(0), (w * prediction).sum(0),
                         (w * y * y).sum(0), (w * prediction * prediction).sum(0),
                         (w * y * prediction).sum(0)])
        return cls(tuple(tuple(row) for row in sums.tolist()), int(mask.sum()))

    @classmethod
    def pool(cls, folds):
        folds = tuple(folds)
        _require(bool(folds) and all(isinstance(f, cls) for f in folds), "need fold moments")
        sums = np.sum([np.asarray(f.sums, np.float64) for f in folds], axis=0)
        return cls(tuple(tuple(row) for row in sums.tolist()), sum(f.rows for f in folds))

    def scores(self):
        sums = np.asarray(self.sums, np.float64)
        values = [_wp_from_moments(sums[:, k]) for k in range(2)]
        return {"t0_mask": values[0], "t1_mask": values[1], "wp_mask": float(np.mean(values))}


class PipelineRun:
    """Validate receipts, freeze artifacts, then permit one final outer evaluation.

    An inner run fits only inner training chains and may select on its inner
    selection fold. A final run refits development chains with a fixed recipe.
    Inputs to fitted stages and teacher-target generation stay fold local.
    """

    def __init__(self, plan, recipe, *, inner_fold=None):
        _require(isinstance(plan, FoldPlan) and isinstance(recipe, FrozenRecipe), "invalid plan or recipe")
        _require(inner_fold is None or type(inner_fold) is int
                 and 0 <= inner_fold < len(plan.inner_folds), "invalid inner fold")
        self._plan, self._recipe, self._inner_fold = plan, recipe, inner_fold
        self._artifacts = {}
        self._locked_sha256 = None
        self._evaluated = False

    @property
    def plan(self):
        return self._plan

    @property
    def recipe(self):
        return self._recipe

    @property
    def inner_fold(self):
        return self._inner_fold

    @property
    def fit_ids(self):
        return self.plan.fit_ids if self.inner_fold is None else self.plan.inner_folds[self.inner_fold].fit_ids

    def guard_fit(self, role, ids):
        _require(self._locked_sha256 is None, "pipeline is locked")
        _require(role in self.recipe.required_roles, "role is disabled or unknown")
        ids = _ids(ids, len(self.plan.chain_ids))
        _require(set(ids) <= set(self.fit_ids), f"{role} uses outer or inner-selection chains")
        return ids

    def register(self, artifact):
        _require(self._locked_sha256 is None, "pipeline is locked")
        _require(isinstance(artifact, Artifact) and artifact.role in ARTIFACT_ROLES, "invalid artifact")
        _require(artifact.name and artifact.name not in self._artifacts, "duplicate or empty artifact name")
        _require(artifact.recipe_sha256 == self.recipe.sha256, "artifact recipe hash differs")
        _require(artifact.fold_sha256 == self.plan.sha256, "artifact fold hash differs")
        if artifact.role == "teacher_targets":
            _require(not artifact.fit_ids, "teacher targets must name generation inputs, not fit rows")
            _require("teacher" in self.recipe.required_roles, "teacher stage is disabled")
        else:
            self.guard_fit(artifact.role, artifact.fit_ids)
        inputs = _ids(artifact.input_ids, len(self.plan.chain_ids), empty=True)
        _require(set(inputs) <= set(self.fit_ids), "artifact inputs use outer or inner-selection chains")
        _require(artifact.selection in ("fixed_final", "inner"), "outer checkpoint selection is forbidden")
        selected = _ids(artifact.selection_ids, len(self.plan.chain_ids), empty=True)
        if artifact.selection == "inner":
            _require(self.inner_fold is not None, "final refit cannot use selected best.pt")
            allowed = set(self.plan.inner_folds[self.inner_fold].selection_ids)
            _require(bool(selected) and set(selected) <= allowed, "selection is not inner-fold local")
        else:
            _require(not selected, "fixed final checkpoint cannot have selection rows")
            _require(Path(artifact.path).name != "best.pt", "fixed final checkpoint cannot be best.pt")
        _require(len(dict(artifact.parents)) == len(artifact.parents), "duplicate artifact parent")
        parent_roles = set()
        for name, digest in artifact.parents:
            parent = self._artifacts.get(name)
            _require(parent is not None and parent.sha256 == digest, "unknown or stale artifact ancestor")
            parent_roles.add(parent.role)
        if artifact.role == "teacher_targets":
            _require("teacher" in parent_roles and bool(inputs), "teacher targets need teacher ancestry and inputs")
        if artifact.role == "student" and "teacher" in self.recipe.required_roles:
            _require("teacher_targets" in parent_roles, "distilled student needs teacher-target ancestry")
            target_inputs = set().union(*(set(self._artifacts[name].input_ids)
                                          for name, _ in artifact.parents
                                          if self._artifacts[name].role == "teacher_targets"))
            _require(set(artifact.fit_ids) <= target_inputs, "teacher targets do not cover student fit rows")
        _require(file_sha256(artifact.path) == artifact.sha256, "artifact content hash differs")
        self._artifacts[artifact.name] = artifact

    def _verify_files(self):
        for artifact in self._artifacts.values():
            _require(file_sha256(artifact.path) == artifact.sha256, "artifact content hash differs after registration")

    def lock(self):
        _require(self._locked_sha256 is None, "pipeline is already locked")
        roles = {a.role for a in self._artifacts.values()}
        _require(set(self.recipe.required_roles) <= roles, "pipeline is missing fitted roles")
        self._verify_files()
        self._locked_sha256 = _digest(self.receipt())
        return self._locked_sha256

    def receipt(self):
        return {"schema_version": 1, "fold_sha256": self.plan.sha256,
                "recipe_sha256": self.recipe.sha256, "inner_fold": self.inner_fold,
                "artifacts": [asdict(a) for a in self._artifacts.values()],
                "locked_sha256": self._locked_sha256, "evaluated": self._evaluated,
                "limitation": "Declared lineage guard; not a data-access sandbox or historically pristine holdout."}

    def evaluate_outer(self, predictions, load_targets):
        """Call load_targets(outer_ids) only after the final pipeline is locked."""
        _require(self._locked_sha256 is not None and self.inner_fold is None,
                 "outer scores are closed until final refit is locked")
        _require(not self._evaluated, "outer evaluation was already opened")
        self._verify_files()
        _require(len(predictions) == len(self.plan.outer_ids), "outer prediction rows differ")
        self._evaluated = True
        y, true_mask = load_targets(self.plan.outer_ids)
        return MetricMoments.from_predictions(y, predictions, true_mask)
