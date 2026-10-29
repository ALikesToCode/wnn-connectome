"""Fit-only hidden PCA, nested ridge selection and fixed signed-area gates."""
import numpy as np
import torch

from scripts.layer_probe import LAMBDAS, SHRINK, bootstrap, fold_ids, ridge, six_moments
from scripts.path_area_features import (
    COHORT_NAMES,
    CONTROLS,
    HIDDEN_DIM,
    KINDS,
    PAIR_INDICES,
    PRODUCT_PAIRS,
    SEED,
    validate_samples,
)
from scripts.prefix_context_core import choose, fit_pca, regression_moments, transform
from scripts.prefix_context_probe import score_moments


def preprocess(data, indices):
    hidden = data["hidden"][indices]
    return fit_pca(hidden.reshape(-1, hidden.shape[-1]), HIDDEN_DIM, False)


def designs(data, indices, pca):
    hidden = np.asarray(data["hidden"][indices], np.float64)
    common = np.concatenate([np.ones((*hidden.shape[:2], 1)), hidden,
                             *[data[key][indices] for key in ("endpoint", "displacement", "time_area")]], -1)
    v = transform(hidden, pca)
    products = v[..., PRODUCT_PAIRS[:, 0]] * v[..., PRODUCT_PAIRS[:, 1]]
    return {"common": common, **{kind: np.concatenate([common, data[kind][indices]], -1)
                                for kind in ("area", "symmetric", "shuffled")},
            "hidden_products": np.concatenate([common, products], -1)}


def stage(fit, fit_ids, other, other_ids, device):
    pca = preprocess(fit, fit_ids)
    a, b = designs(fit, fit_ids, pca), designs(other, other_ids, pca)
    saved = {**{f"hidden_{key}": value for key, value in pca.items()},
             "fit_ids": fit["ids"][fit_ids], "other_ids": other["ids"][other_ids]}
    receipt = {"hidden_explained_ratio": pca["explained_ratio"].tolist()}
    return {kind: regression_moments(value, fit, fit_ids, device) for kind, value in a.items()}, b, receipt, saved


def fold_errors(fitted, designs_held, fit, held, device):
    errors, baseline = {}, None
    for kind in KINDS:
        va, vb, vc = regression_moments(designs_held[kind], fit, held, device)
        baseline = vc.cpu().numpy()
        errors[kind] = np.zeros((2, len(LAMBDAS), len(SHRINK)))
        for target in range(2):
            for i, lam in enumerate(LAMBDAS):
                coef = ridge(fitted[kind][0][target], fitted[kind][1][target], lam)
                linear, quad = float(coef @ vb[target]), float(coef @ va[target] @ coef)
                errors[kind][target, i] = [float(vc[target]) - 2 * s * linear + s * s * quad for s in SHRINK]
    return errors, baseline


def prediction_moments(data, predictions):
    weights = torch.from_numpy(data["p3"].astype(np.float64) * data["inverse"])
    y = torch.from_numpy(np.asarray(data["y"], np.float32))
    return {kind: six_moments(y, torch.from_numpy(np.asarray(pred, np.float32)), weights).numpy()
            for kind, pred in predictions.items()}


@torch.no_grad()
def fit_pair(fit, evaluation, pair=0, device="cpu"):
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
        a, b, receipt, values = stage(fit, inner, fit, held, device)
        report["preprocessing"][f"fold{fold}"] = receipt
        saved.update({f"fold{fold}_{key}": value for key, value in values.items()})
        fold_sse, fold_baseline = fold_errors(a, b, fit, held, device)
        baseline += fold_baseline
        for kind in KINDS:
            errors[kind] += fold_sse[kind]
    a, b, receipt, values = stage(fit, np.arange(len(fit["ids"])), evaluation,
                                 np.arange(len(evaluation["ids"])), device)
    report["preprocessing"]["full"] = receipt
    saved.update({f"full_{key}": value for key, value in values.items()})
    predictions = {"base": evaluation["pred"]}
    for kind in KINDS:
        choices = [choose(errors[kind][target], baseline[target]) for target in range(2)]
        coef = torch.stack([choice["shrink"] * ridge(a[kind][0][t], a[kind][1][t], choice["lambda"])
                            for t, choice in enumerate(choices)], -1).cpu().numpy()
        predictions[kind] = evaluation["pred"].astype(np.float64) + b[kind] @ coef
        report["choices"][kind] = choices
        saved[f"coef_{kind}"], saved[f"cv_sse_{kind}"] = coef, errors[kind]
    return report, saved, prediction_moments(evaluation, predictions)


def summarize(moments, chains, seed):
    scores = {kind: score_moments(value) for kind, value in moments.items()}
    comparisons = {reference: {"gain": scores["area"]["mean"] - scores[reference]["mean"],
                               "ci95": bootstrap(moments[reference], moments["area"], chains,
                                                 seed=seed, repeats=1000)} for reference in ("base", *CONTROLS)}
    checks = {"gain_base": comparisons["base"]["gain"] >= .002,
              **{f"gain_{key}": comparisons[key]["gain"] >= .001 for key in CONTROLS},
              **{f"ci_lower_{key}": comparisons[key]["ci95"][0] > 0 for key in CONTROLS},
              **{f"target_{target}_no_loss": scores["area"][target] >= scores["base"][target] - .0005
                 for target in ("t0", "t1")}}
    return {"scores": scores, "area_comparisons": comparisons, "checks": checks,
            "passed": bool(all(checks.values())), "sequences": len(chains),
            "known_chains": len(np.unique(chains))}


def screen(packets, device):
    if set(packets) != set(COHORT_NAMES):
        raise ValueError("exactly four named fitting/evaluation cohorts required")
    for i, name in enumerate(COHORT_NAMES):
        validate_samples(packets[name])
        for other in COHORT_NAMES[:i]:
            if np.intersect1d(packets[name]["chains"], packets[other]["chains"]).size:
                raise ValueError("screen cohorts share known recording chains")
    report, saved, evaluated = {"pairs": {}, "evaluations": {}}, {}, []
    for pair in range(2):
        fit, evaluation = packets[f"fit{pair}"], packets[f"eval{pair}"]
        fitted, artifacts, moments = fit_pair(fit, evaluation, pair, device)
        report["pairs"][str(pair)] = fitted
        report["evaluations"][f"eval{pair}"] = summarize(moments, evaluation["chains"], SEED + pair)
        saved.update({f"pair{pair}_{key}": value for key, value in artifacts.items()})
        saved.update({f"eval{pair}_{kind}_moments": value for kind, value in moments.items()})
        evaluated.append(moments)
    pooled = {kind: np.concatenate([value[kind] for value in evaluated]) for kind in ("base", *KINDS)}
    chains = np.concatenate([packets[f"eval{pair}"]["chains"] for pair in range(2)])
    report["evaluations"]["pooled"] = summarize(pooled, chains, SEED + 2)
    report["passed"] = all(report["evaluations"][f"eval{pair}"]["passed"] for pair in range(2))
    for name, packet in packets.items():
        saved.update({f"{name}_{key}": value for key, value in packet.items()})
    saved.update(hidden_product_pair_indices=PAIR_INDICES, hidden_product_pairs=PRODUCT_PAIRS)
    return report, saved
