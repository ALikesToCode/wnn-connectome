"""Frozen-GRU state holds on causal transition types versus A-rate-matched random holds.

Feature history always advances exactly. Only recurrent hidden-state updates are suppressed.
Random controls match rates in expectation using A-only constants, never future sequence counts.
These are out-of-training-distribution interventions, not proof of a causal prediction ceiling.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from connectome.data import WARMUP, holdout_split
from connectome.model import ModelConfig, SeqModel, act, event_scan
from connectome.train import RUNS, VALID_B, detach
from scripts.layer_probe import bootstrap, open_split, six_moments, wp

KINDS = {"all_quiet": 0, "i1_only": 1, "i0_nonprice": 2, "i0_price": 3}


def transition_kind(x, previous):
    prev = torch.cat([previous[:, None], x[:, :-1]], 1)
    change = x != prev
    kind = torch.where(change[..., 104:].any(-1), 4, 0)
    kind = torch.where(change[..., 52:104].any(-1), 1, kind)
    kind = torch.where(change[..., 22:52].any(-1), 2, kind)
    return torch.where(change[..., :22].any(-1), 3, kind)


@torch.no_grad()
def forward(model, x, state=None, kind=None, rate=None, uniforms=None):
    if (kind is not None and kind not in range(5)) or (rate is not None and not 0 <= rate <= 1):
        raise ValueError("invalid transition kind or probability")
    if kind is not None and rate is not None:
        raise ValueError("choose a transition hold or a random hold, not both")
    if rate is not None and (uniforms is None or uniforms.shape != x.shape[:2]):
        raise ValueError("random control requires matching explicit uniforms")
    fresh = state is None
    fstate, hs = (model.init_feat_state(x[:, 0]), [None] * len(model.rnns)) if fresh else state
    kinds = transition_kind(x, fstate[0])
    held = torch.zeros_like(kinds, dtype=torch.bool)
    if kind is not None:
        held = kinds == kind
    if rate is not None:
        held = uniforms < rate
    if fresh:
        held[:, 0] = False
    f, fstate = model.features(x, fstate)
    u = (f - model.feat_mean) / model.feat_std
    if model.cfg.d_in:
        u = act(model.cfg.in_act, model.inp(u))
    states = []
    for rnn, h in zip(model.rnns, hs):
        u, h = rnn(u, h) if kind is None and rate is None else event_scan(rnn, u, ~held, h)
        states.append(h)
    return model.head(u) * model.cfg.out_scale, detach((fstate, states), clone=True), held


def fit_rates(arrays, ids):
    count, total = np.zeros(5, np.int64), 0
    for sid in ids:
        x = torch.from_numpy(np.array(arrays["X"][sid:sid + 1], copy=True))
        kinds = transition_kind(x, x[:, 0])[:, WARMUP:]
        count += torch.bincount(kinds.flatten(), minlength=5).numpy()
        total += kinds.numel()
    return {name: float(count[k] / total) for name, k in KINDS.items()}


@torch.no_grad()
def evaluate(model, arrays, ids, rates, batch, device, proxy):
    modes = {"base": {}, **{f"hold_{k}": {"kind": v} for k, v in KINDS.items()},
             **{f"random_{k}": {"rate": rates[k]} for k in KINDS}}
    sums, count = {k: [] for k in modes}, {k: 0 for k in modes}
    length = arrays["X"].shape[1]
    for a in range(0, len(ids), batch):
        seqs = ids[a:a + batch]
        uniforms = torch.from_numpy(np.stack([np.random.default_rng(70000 + int(sid) + int(proxy) * 100000)
                                             .random(length, dtype=np.float32) for sid in seqs])).to(device)
        states = {k: None for k in modes}
        accum = {k: torch.zeros(len(seqs), 6, 2, dtype=torch.float64, device=device) for k in modes}
        for s in range(0, length, 1000):
            x = torch.from_numpy(np.array(arrays["X"][seqs, s:s + 1000], copy=True)).to(device)
            y = torch.from_numpy(np.array(arrays["Y"][seqs, s:s + 1000], copy=True)).to(device)
            row = torch.from_numpy(np.array(arrays["P3" if proxy else "M"][seqs, s:s + 1000],
                                            dtype=np.float32)).to(device)
            lo = max(0, WARMUP - s)
            row[:, :lo] = 0
            for name, kwargs in modes.items():
                p, states[name], held = forward(model, x, states[name],
                                                uniforms=uniforms[:, s:s + 1000], **kwargs)
                accum[name] += six_moments(y, p, row)
                count[name] += int(held[:, lo:].sum())
        for name, value in accum.items():
            sums[name].append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in sums.items()}, {k: v / (len(ids) * (length - WARMUP))
                                                          for k, v in count.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="gru128_ens6_e6")
    ap.add_argument("--sequences", type=int, default=256)
    ap.add_argument("--fit-sequences", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or args.out.with_suffix(".npz").exists():
        ap.error("choose new output paths; existing results are never overwritten")
    if min(args.sequences, args.fit_sequences, args.batch) < 1:
        ap.error("positive sample/batch sizes required")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.4)
    ckpath = RUNS / args.run / "last.pt"
    ck = torch.load(ckpath, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_json(ck["config"])
    if cfg.rnn != "gru" or cfg.extra or cfg.head_hidden or cfg.residual:
        ap.error("only plain GRUs with a linear head are supported by this diagnostic")
    model = SeqModel(cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"])
    train, valid = open_split("train"), open_split("valid")
    meta = json.loads((RUNS / args.run / "meta.json").read_text())
    if meta["args"]["train_on_valid"] or meta["args"]["init"]:
        ap.error("use a train-only checkpoint with explicit holdout provenance")
    hold = holdout_split(len(train["X"]), meta["args"]["holdout"])[1]
    A = np.setdiff1d(np.arange(len(valid["X"])), VALID_B)
    fit = np.sort(np.random.default_rng(31).choice(A, min(args.fit_sequences, len(A)), replace=False))
    b = np.sort(np.random.default_rng(20261028).choice(VALID_B, min(args.sequences, len(VALID_B)), replace=False))
    h = np.sort(np.random.default_rng(20261028).choice(hold, min(args.sequences, len(hold)), replace=False))
    chains = np.load(RUNS / "probes/chain_ids_m2.npy")
    tr_groups, va_groups = chains[:len(train["X"])], chains[len(train["X"]):]
    rates = fit_rates(valid, fit)
    report = {"run": args.run, "checkpoint_sha256": hashlib.sha256(ckpath.read_bytes()).hexdigest(),
              "fit_rate_sequence_ids": fit.tolist(), "A_rates": rates, "results": {},
              "limitations": ["state holds are out-of-training-distribution counterfactuals",
                              "random controls match A rates in expectation, not future per-sequence counts",
                              "first row always initializes state; feature state always advances",
                              "all mode scores are diagnostic; only the A-selected mode can qualify",
                              "B and train holdout are reused; conditional bootstrap omits selection uncertainty"],
              "screen_gate": "A-selected actual transition hold: B gain >= .002 with positive chain CI; holdout gain >= -.0005"}
    saved, selected = {}, None
    start = time.monotonic()
    for cohort, arrays, ids, groups, proxy in (("A", valid, fit, va_groups, False),
                                              ("B", valid, b, va_groups, False),
                                              ("holdout", train, h, tr_groups, True)):
        moments, held_rates = evaluate(model, arrays, ids, rates, args.batch, device, proxy)
        if cohort == "A":
            selected = max(("base", *(f"hold_{k}" for k in KINDS)), key=lambda k: wp(moments[k]))
            report["A_selected_mode"] = selected
        result = {"sequence_ids": ids.tolist(), "base": wp(moments["base"]), "modes": {}}
        for name, value in moments.items():
            result["modes"][name] = {"wp": wp(value), "gain": wp(value) - result["base"],
                                      "held_fraction": held_rates[name],
                                      "ci95_chain": bootstrap(moments["base"], value, groups[ids])}
        for kind in KINDS:
            name = f"hold_{kind}"
            result["modes"][name]["gain_vs_random"] = wp(moments[name]) - wp(moments[f"random_{kind}"])
        report["results"][cohort] = result
        saved.update({f"{cohort}_{name}": value for name, value in moments.items()})
        print(json.dumps({"cohort": cohort, "A_selected": selected, "base": result["base"],
                          "modes": result["modes"]}), flush=True)
    chosen_B = report["results"]["B"]["modes"][selected]
    chosen_H = report["results"]["holdout"]["modes"][selected]
    report["screen_pass"] = bool(selected != "base" and chosen_B["gain"] >= .002
                                 and chosen_B["ci95_chain"][0] > 0 and chosen_H["gain"] >= -.0005)
    report["elapsed_seconds"] = time.monotonic() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
    with args.out.with_suffix(".npz").open("xb") as f:
        np.savez(f, **saved)
    print(f"Saved {args.out}; selected {selected}; screen pass {report['screen_pass']}", flush=True)


if __name__ == "__main__":
    main()
