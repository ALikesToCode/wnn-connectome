"""Fit-only preprocessing and controlled residual readouts for fixed prefix context."""
import numpy as np
import torch

from connectome.data import holdout_split
from scripts.layer_probe import LAMBDAS, SHRINK, fold_ids, ridge, six_moments

SEED = 20261029
PREFIX = 99
ROWS = 128
CONTEXT_DIM = 4
HIDDEN_DIM = 16
KINDS = ("additive", "interaction", "shuffled_interaction_only", "hidden_products")
PAIR_INDICES = np.sort(np.random.default_rng(SEED).choice(136, 64, replace=False))
PRODUCT_PAIRS = np.array([(i, j) for i in range(HIDDEN_DIM) for j in range(i, HIDDEN_DIM)])[PAIR_INDICES]


def select_cohorts(chains, n_train, n_valid, size=256, holdout=400):
    """Consume distinct shuffled chains, dropping excess members after each exact quota."""
    chains = np.asarray(chains)
    if chains.shape != (n_train + n_valid,) or chains.dtype.kind not in "iu" or (chains < 0).any():
        raise ValueError("invalid complete nonnegative integer chain metadata")
    if size < 4 or not 0 < holdout < n_train:
        raise ValueError("invalid cohort size or holdout")
    fitting, excluded = holdout_split(n_train, holdout, seed=0)
    train_chains = chains[:n_train]
    pool = fitting[~np.isin(train_chains[fitting], train_chains[excluded])]
    if len(pool) < 4 * size:
        raise ValueError("too few fitting sequences after holdout-chain exclusions")
    rng = np.random.default_rng(SEED)
    order = iter(rng.permutation(np.unique(train_chains[pool])))
    cohorts = []
    for _ in range(4):
        selected = []
        while len(selected) < size:
            chain = next(order, None)
            if chain is None:
                raise ValueError("too few disjoint chains to fill four exact cohorts")
            members = pool[train_chains[pool] == chain]
            selected.extend(rng.permutation(members)[:size - len(selected)].tolist())
        cohorts.append(np.sort(np.asarray(selected, dtype=np.int64)))
    for pair, ids in enumerate((cohorts[0], cohorts[2])):
        folds = fold_ids(train_chains[ids], seed=SEED + pair)
        if any(np.count_nonzero(folds != k) < CONTEXT_DIM for k in range(4)):
            raise ValueError("a fitting cohort cannot support four chain/PCA folds")
    return cohorts, {"eligible_sequences": len(pool), "holdout_sequences": len(excluded),
                     "holdout_chains": len(np.unique(train_chains[excluded])),
                     "chain_linked_fitting_excluded": len(fitting) - len(pool)}


def prefix_features(x):
    """Only raw rows 0:99; population standard deviations, no labels or future rows."""
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1] < PREFIX or x.shape[2] != 112:
        raise ValueError("prefix inputs require shape (N,T>=99,112)")
    prefix = np.asarray(x[:, :PREFIX], np.float64)
    if not np.isfinite(prefix).all():
        raise ValueError("nonfinite prefix inputs")
    return np.concatenate([prefix.mean(1), prefix.std(1, ddof=0)], axis=1)


def sampled_rows(ids, length):
    if length - PREFIX < ROWS:
        raise ValueError("sequence is too short for 128 distinct post-prefix samples")
    return np.stack([np.sort(np.random.default_rng(np.random.SeedSequence([SEED, 1, int(sid)]))
                             .choice(np.arange(PREFIX, length), ROWS, replace=False)) for sid in ids])


def fit_pca(values, dimension, standardize):
    values = np.asarray(values, np.float64)
    if values.ndim != 2 or min(values.shape) < dimension or not np.isfinite(values).all():
        raise ValueError("finite, adequately sized PCA fitting matrix required")
    mean = values.mean(0)
    scale = values.std(0, ddof=0) if standardize else np.ones(values.shape[1])
    scale = np.where(scale > 1e-12, scale, 1.0)
    centered = (values - mean) / scale
    eigenvalues, vectors = np.linalg.eigh(centered.T @ centered / max(1, len(values) - 1))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    components = vectors[:, order[:dimension]].T
    signs = np.sign(components[np.arange(dimension), np.abs(components).argmax(1)])
    components = components * signs[:, None]
    explained = eigenvalues[:dimension] / eigenvalues.sum() if eigenvalues.sum() else np.zeros(dimension)
    return {"mean": mean, "scale": scale, "components": components, "explained_ratio": explained}


def transform(values, pca):
    return ((np.asarray(values, np.float64) - pca["mean"]) / pca["scale"]) @ pca["components"].T


def preprocess(data, indices):
    return {"context": fit_pca(data["context"][indices], CONTEXT_DIM, True),
            "hidden": fit_pca(data["hidden"][indices].reshape(-1, data["hidden"].shape[-1]), HIDDEN_DIM, False)}


def class_shuffle(classes, seed):
    classes = np.asarray(classes)
    if classes.ndim != 1 or classes.dtype.kind not in "iu" or (classes < 0).any():
        raise ValueError("one nonnegative integer class per sequence required")
    rng, permutation = np.random.default_rng(seed), np.arange(len(classes))
    singletons = 0
    for cls in np.unique(classes):
        ids = np.flatnonzero(classes == cls)
        permutation[ids] = rng.permutation(ids)
        singletons += int(len(ids) == 1)
    return permutation, {"sequences": len(classes), "singleton_sequences": singletons,
                         "unchanged_sequences": int(np.count_nonzero(permutation == np.arange(len(classes))))}


def designs(data, indices, pca, seed):
    hidden = np.asarray(data["hidden"][indices], np.float64)
    z = transform(data["context"][indices], pca["context"])
    v = transform(hidden, pca["hidden"])
    permutation, info = class_shuffle(data["classes"][indices], seed)
    info["context_value_unchanged"] = int(np.count_nonzero(np.all(z == z[permutation], axis=1)))
    actual = np.broadcast_to(z[:, None, :], (*hidden.shape[:2], CONTEXT_DIM))
    additive = np.concatenate([np.ones((*hidden.shape[:2], 1)), hidden, actual], axis=-1)
    interaction = (z[:, None, :, None] * v[:, :, None, :]).reshape(*hidden.shape[:2], -1)
    shuffled = (z[permutation, None, :, None] * v[:, :, None, :]).reshape(*hidden.shape[:2], -1)
    products = v[..., PRODUCT_PAIRS[:, 0]] * v[..., PRODUCT_PAIRS[:, 1]]
    return {"additive": additive,
            "interaction": np.concatenate([additive, interaction], -1),
            "shuffled_interaction_only": np.concatenate([additive, shuffled], -1),
            "hidden_products": np.concatenate([additive, products], -1)}, permutation, info


def validate_samples(data):
    required = {"ids", "chains", "classes", "rows", "inverse", "context", "hidden", "pred", "y", "p3"}
    if set(data) != required:
        raise ValueError("sample packet has unexpected or missing fields")
    n, rows, width = data["hidden"].shape
    shapes = {"ids": (n,), "chains": (n,), "classes": (n,), "rows": (n, rows),
              "inverse": (n, rows), "context": (n, 224), "pred": (n, rows, 2),
              "y": (n, rows, 2), "p3": (n, rows)}
    if not n or not rows or width < HIDDEN_DIM or any(data[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("invalid sample packet dimensions")
    if any(not np.isfinite(value).all() for value in data.values()):
        raise ValueError("nonfinite sample packet")
    if (len(np.unique(data["ids"])) != n or (data["rows"] < PREFIX).any()
            or (np.diff(data["rows"], axis=1) <= 0).any() or (data["inverse"] <= 0).any()
            or (data["p3"] < 0).any() or (data["p3"] > 1).any()
            or any(data[k].dtype.kind not in "iu" or (data[k] < 0).any() for k in ("ids", "chains", "classes", "rows"))):
        raise ValueError("invalid sample identifiers, positions or weights")


def regression_moments(design, data, indices, device):
    x = torch.as_tensor(design.reshape(-1, design.shape[-1]), dtype=torch.float64, device=device)
    y = torch.as_tensor(data["y"][indices].reshape(-1, 2), dtype=torch.float64, device=device).clamp(-2, 2)
    p = torch.as_tensor(data["pred"][indices].reshape(-1, 2), dtype=torch.float64, device=device)
    row = torch.as_tensor((data["p3"][indices].astype(np.float64) * data["inverse"][indices]).reshape(-1), device=device)
    w, residual = y.abs() * row[:, None], y - p
    matrices, vectors = [], []
    for target in range(2):
        matrices.append(x.T @ (x * w[:, target, None]))
        vectors.append(x.T @ (w[:, target] * residual[:, target]))
    return torch.stack(matrices), torch.stack(vectors), (w * residual.square()).sum(0)


def stage(fit, fit_ids, other, other_ids, pair, fold, device):
    pca = preprocess(fit, fit_ids)
    seed_a = np.random.SeedSequence([SEED, 2, pair, fold, 0])
    seed_b = np.random.SeedSequence([SEED, 2, pair, fold, 1])
    a, permutation_a, info_a = designs(fit, fit_ids, pca, seed_a)
    b, permutation_b, info_b = designs(other, other_ids, pca, seed_b)
    receipt = {"context_explained_ratio": pca["context"]["explained_ratio"].tolist(),
               "hidden_explained_ratio": pca["hidden"]["explained_ratio"].tolist(),
               "fit_shuffle": info_a, "other_shuffle": info_b,
               "shuffle_seed_entropy": [seed_a.entropy, seed_b.entropy]}
    saved = {f"{name}_{key}": value for name, values in pca.items() for key, value in values.items()}
    saved.update(fit_ids=fit["ids"][fit_ids], other_ids=other["ids"][other_ids],
                 fit_shuffled_ids=fit["ids"][fit_ids][permutation_a],
                 other_shuffled_ids=other["ids"][other_ids][permutation_b])
    moments_a = {kind: regression_moments(value, fit, fit_ids, device) for kind, value in a.items()}
    return moments_a, b, receipt, saved


def choose(errors, baseline):
    best = {"lambda": LAMBDAS[-1], "shrink": 0.0, "cv_sse": float(baseline)}
    for i, lam in enumerate(LAMBDAS):
        j = int(np.argmin(errors[i]))
        if errors[i, j] < best["cv_sse"]:
            best = {"lambda": lam, "shrink": SHRINK[j], "cv_sse": float(errors[i, j])}
    best.update(cv_baseline_sse=float(baseline), cv_sse_gain=1 - best["cv_sse"] / baseline if baseline else 0.0)
    return best


def prediction_moments(data, predictions):
    row = data["p3"].astype(np.float64) * data["inverse"]
    y = torch.from_numpy(np.asarray(data["y"], np.float32))
    return {part: {kind: six_moments(y, torch.from_numpy(np.asarray(pred, np.float32)),
                                    torch.from_numpy(weights)).numpy() for kind, pred in predictions.items()}
            for part, weights in (("all", row), ("early_99_500", row * (data["rows"] < 500)))}


@torch.no_grad()
def fit_pair(fit, evaluation, pair=0, device="cpu"):
    """Nested chain CV refits both PCAs and both independent shuffle maps in every fold."""
    validate_samples(fit)
    validate_samples(evaluation)
    if np.intersect1d(fit["chains"], evaluation["chains"]).size:
        raise ValueError("fit/evaluation chains overlap")
    folds = fold_ids(fit["chains"], seed=SEED + pair)
    errors = {kind: np.zeros((2, len(LAMBDAS), len(SHRINK))) for kind in KINDS}
    baseline = np.zeros(2)
    report, saved = {"preprocessing": {}, "choices": {}}, {"fold_ids": folds}
    for fold in range(4):
        inner, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        a, b, receipt, values = stage(fit, inner, fit, held, pair, fold, device)
        report["preprocessing"][f"fold{fold}"] = receipt
        saved.update({f"fold{fold}_{key}": value for key, value in values.items()})
        for kind in KINDS:
            va, vb, vc = regression_moments(b[kind], fit, held, device)
            if kind == "additive":
                baseline += vc.cpu().numpy()
            for target in range(2):
                for i, lam in enumerate(LAMBDAS):
                    coef = ridge(a[kind][0][target], a[kind][1][target], lam)
                    linear, quad = float(coef @ vb[target]), float(coef @ va[target] @ coef)
                    errors[kind][target, i] += [float(vc[target]) - 2 * s * linear + s * s * quad for s in SHRINK]
    fit_ids, eval_ids = np.arange(len(fit["ids"])), np.arange(len(evaluation["ids"]))
    a, b, receipt, values = stage(fit, fit_ids, evaluation, eval_ids, pair, 4, device)
    report["preprocessing"]["full"] = receipt
    saved.update({f"full_{key}": value for key, value in values.items()})
    predictions = {"base": evaluation["pred"]}
    for kind in KINDS:
        choices = [choose(errors[kind][target], baseline[target]) for target in range(2)]
        coefs = [choice["shrink"] * ridge(a[kind][0][t], a[kind][1][t], choice["lambda"])
                 for t, choice in enumerate(choices)]
        coef = torch.stack(coefs, -1).cpu().numpy()
        predictions[kind] = evaluation["pred"].astype(np.float64) + b[kind] @ coef
        report["choices"][kind] = choices
        saved[f"coef_{kind}"], saved[f"cv_sse_{kind}"] = coef, errors[kind]
    return report, saved, prediction_moments(evaluation, predictions)
