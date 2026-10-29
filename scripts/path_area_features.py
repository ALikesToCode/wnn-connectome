"""Fixed causal path features and chain exclusions for the signed-area screen."""
import numpy as np

from connectome.data import holdout_split
from scripts.layer_probe import fold_ids

SEED = 2026102902
PREFIX, ROWS, WINDOW, HIDDEN_DIM = 99, 128, 64, 8
COHORT_NAMES = ("fit0", "eval0", "fit1", "eval1")
KINDS = ("common", "area", "symmetric", "shuffled", "hidden_products")
CONTROLS = ("common", "symmetric", "shuffled", "hidden_products")
PAIR_INDICES = np.sort(np.random.default_rng(SEED).choice(36, 16, replace=False))
PRODUCT_PAIRS = np.array([(i, j) for i in range(8) for j in range(i, 8)])[PAIR_INDICES]


def select_cohorts(chains, n_train, n_valid, prior_ids, size=256, holdout=400):
    """Consume disjoint chains; unused members of a consumed chain stay excluded."""
    chains, prior_ids = np.asarray(chains), np.asarray(prior_ids)
    if chains.shape != (n_train + n_valid,) or chains.dtype.kind not in "iu" or (chains < 0).any():
        raise ValueError("invalid complete nonnegative integer chain metadata")
    if (prior_ids.ndim != 1 or not len(prior_ids) or prior_ids.dtype.kind not in "iu"
            or len(np.unique(prior_ids)) != len(prior_ids) or (prior_ids < 0).any()
            or (prior_ids >= n_train).any() or size < 4 or not 0 < holdout < n_train):
        raise ValueError("invalid prior cohort IDs, cohort size or holdout")
    fitting, holdout_ids = holdout_split(n_train, holdout, seed=0)
    train_chains = chains[:n_train]
    after_holdout = fitting[~np.isin(train_chains[fitting], train_chains[holdout_ids])]
    pool = after_holdout[~np.isin(train_chains[after_holdout], train_chains[prior_ids])]
    if len(pool) < 4 * size:
        raise ValueError("too few fitting sequences after holdout and prior-chain exclusions")
    rng = np.random.default_rng(SEED)
    order, cohorts = iter(rng.permutation(np.unique(train_chains[pool]))), []
    for _ in range(4):
        selected = []
        while len(selected) < size:
            chain = next(order, None)
            if chain is None:
                raise ValueError("too few disjoint chains for four exact cohorts")
            members = pool[train_chains[pool] == chain]
            selected.extend(rng.permutation(members)[:size - len(selected)].tolist())
        cohorts.append(np.sort(np.asarray(selected, np.int64)))
    for pair, ids in enumerate((cohorts[0], cohorts[2])):
        fold_ids(train_chains[ids], seed=SEED + pair)
    return cohorts, {"eligible_sequences": len(pool), "holdout_sequences": len(holdout_ids),
                     "holdout_chains": len(np.unique(train_chains[holdout_ids])),
                     "holdout_chain_linked_fitting_excluded": len(fitting) - len(after_holdout),
                     "prior_sequences": len(prior_ids), "prior_chains": len(np.unique(train_chains[prior_ids])),
                     "prior_chain_excluded_after_holdout": len(after_holdout) - len(pool)}


def sampled_rows(ids, length):
    if length - PREFIX < ROWS:
        raise ValueError("sequence is too short for 128 distinct post-prefix samples")
    return np.stack([np.sort(np.random.default_rng(np.random.SeedSequence([SEED, 1, int(sid)]))
                             .choice(np.arange(PREFIX, length), ROWS, replace=False)) for sid in ids])


def source_projection(weight, mean, std):
    """Use only the frozen raw-input columns; retain the actual SVD, including ties."""
    weight, mean, std = (np.asarray(value, np.float64) for value in (weight, mean, std))
    if (weight.ndim != 2 or weight.shape[0] < 4 or weight.shape[1] < 104
            or mean.ndim != 1 or std.shape != mean.shape or len(mean) < 104):
        raise ValueError("projection requires raw input columns and first 104 normalization coordinates")
    weight, mean, std = weight[:, :104], mean[:104], std[:104]
    if any(not np.isfinite(value).all() for value in (weight, mean, std)) or (std <= 0).any():
        raise ValueError("finite projection weights and positive normalization scales required")
    left, singular, right = [], [], []
    for start in (0, 52):
        u, s, vh = np.linalg.svd(weight[:, start:start + 52], full_matrices=False)
        signs = np.sign(vh[np.arange(len(vh)), np.abs(vh).argmax(1)])
        left.append(u * signs[None, :])
        singular.append(s)
        right.append(vh * signs[:, None])
    return {"matrix": np.stack(right)[:, :4], "singular_values": np.stack(singular),
            "svd_left": np.stack(left), "svd_right": np.stack(right),
            "input_weight": weight.copy(), "mean": mean.copy(), "std": std.copy()}


def project_raw(x, projection):
    x = np.asarray(x)
    if x.ndim < 2 or x.shape[-1] != 112:
        raise ValueError("raw projection requires 112 input columns")
    normalized = (np.asarray(x[..., :104], np.float64) - projection["mean"]) / projection["std"]
    if not np.isfinite(normalized).all():
        raise ValueError("nonfinite raw input projection")
    return np.concatenate([normalized[..., a:a + 52] @ projection["matrix"][i].T
                           for i, a in enumerate((0, 52))], axis=-1)


def signed_area(increments):
    increments = np.asarray(increments, np.float64)
    if increments.ndim < 2 or increments.shape[-1] != 8 or not increments.shape[-2]:
        raise ValueError("signed area requires a nonempty eight-coordinate increment path")
    previous = np.cumsum(increments, axis=-2) - increments
    return .5 * (np.einsum("...ki,...kj->...ij", previous[..., :4], increments[..., 4:])
                 - np.einsum("...ki,...kj->...ij", increments[..., :4], previous[..., 4:]))


def time_area(increments):
    increments = np.asarray(increments, np.float64)
    n = increments.shape[-2]
    previous = np.cumsum(increments, axis=-2) - increments
    return .5 * ((np.arange(n)[:, None] / n) * increments - previous / n).sum(axis=-2)


def joint_permutations(ids, rows):
    return np.stack([np.stack([np.random.default_rng(np.random.SeedSequence([SEED, 3, int(sid), int(row)]))
                               .permutation(WINDOW).astype(np.uint8) for row in positions])
                     for sid, positions in zip(ids, rows)])


def path_features(q, ids, rows):
    """Gather only 65-by-8 causal windows, never windows in the 104 raw dimensions."""
    q, ids, rows = np.asarray(q, np.float64), np.asarray(ids), np.asarray(rows)
    if (q.ndim != 3 or q.shape[-1] != 8 or ids.shape != (len(q),) or rows.ndim != 2
            or len(rows) != len(q) or rows.dtype.kind not in "iu"
            or (rows < WINDOW).any() or (rows >= q.shape[1]).any()):
        raise ValueError("invalid causal path window identifiers or positions")
    windows = q[np.arange(len(q))[:, None, None], rows[..., None] + np.arange(-WINDOW, 1)]
    if not np.isfinite(windows).all():
        raise ValueError("nonfinite causal path window")
    increments = np.diff(windows, axis=-2)
    endpoint, displacement = windows[..., -1, :], windows[..., -1, :] - windows[..., 0, :]
    permutations = joint_permutations(ids, rows)
    shuffled = np.take_along_axis(increments, permutations[..., None], axis=-2)
    return {"endpoint": endpoint, "displacement": displacement, "time_area": time_area(increments),
            "area": signed_area(increments).reshape(*rows.shape, 16),
            "symmetric": (displacement[..., :4, None] * displacement[..., None, 4:]).reshape(*rows.shape, 16),
            "shuffled": signed_area(shuffled).reshape(*rows.shape, 16), "permutations": permutations}


def validate_samples(data):
    required = {"ids", "chains", "rows", "inverse", "hidden", "pred", "y", "p3",
                "endpoint", "displacement", "time_area", "area", "symmetric", "shuffled", "permutations"}
    if set(data) != required or data["hidden"].ndim != 3:
        raise ValueError("sample packet has unexpected fields or hidden dimensions")
    n, rows, width = data["hidden"].shape
    shapes = {"ids": (n,), "chains": (n,), "rows": (n, rows), "inverse": (n, rows),
              "pred": (n, rows, 2), "y": (n, rows, 2), "p3": (n, rows),
              **{k: (n, rows, 8) for k in ("endpoint", "displacement", "time_area")},
              **{k: (n, rows, 16) for k in ("area", "symmetric", "shuffled")},
              "permutations": (n, rows, WINDOW)}
    if (not n or not rows or width < HIDDEN_DIM or any(data[k].shape != shape for k, shape in shapes.items())
            or any(not np.isfinite(value).all() for value in data.values())):
        raise ValueError("invalid or nonfinite sample packet dimensions")
    if (len(np.unique(data["ids"])) != n or (data["rows"] < PREFIX).any()
            or (np.diff(data["rows"], axis=1) <= 0).any() or (data["inverse"] <= 0).any()
            or (data["p3"] < 0).any() or (data["p3"] > 1).any()
            or any(data[k].dtype.kind not in "iu" or (data[k] < 0).any() for k in ("ids", "chains", "rows", "permutations"))
            or not np.all(np.sort(data["permutations"], axis=-1) == np.arange(WINDOW))):
        raise ValueError("invalid sample identifiers, positions, permutations or weights")
