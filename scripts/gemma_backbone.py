"""Gemma 4 E2B as a pretrained causal backbone on the numeric inputs (RESEARCH_20261031_SCALE_LLM.md, arm C).

The production inputs (112 raw + 112 differences, standardised exactly as SeqModel) pass through
Linear(224 -> 1536) as the input embeddings of the Gemma 4 E2B text decoder, and a linear head reads both targets
at every position. Token embeddings are dropped; the per-layer inputs use only Gemma's context projection of those
embeddings (no token identities exist). LoRA adapts every attention and MLP projection; the input projection
and head train fully. Training windows are `--window` rows from random fitting sequences; the loss is
train.weighted_mse with P3 row weights and the LA16ENS target (as arm A) on rows `--burn` onward. Evaluation
slides the same windows with stride window - burn over whole sequences and scores valid B (true mask) and the
400-sequence train holdout (|y| x P3), as scripts/holdout_eval.py.

    PYTHONPATH=. .venv/bin/python scripts/gemma_backbone.py --name gemma4e2b_la16ens --steps 20000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from connectome import gemma_checkpoint
from connectome.data import Split, T, holdout_split
from connectome.metric import score
from connectome.model import ModelConfig, SeqModel
from connectome.train import VALID_B, fit_feature_stats, weighted_mse
from scripts.holdout_eval import soft_wp

RUNS = Path(__file__).resolve().parents[1] / "runs"
GEMMA = Path(os.environ.get("GEMMA_DIR", "/home/mysterious/storage/models/gemma-4-E2B"))


class GemmaRegressor(nn.Module):
    def __init__(self, feats: SeqModel, rank: int):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import Gemma4ForConditionalGeneration

        # the checkpoint is multimodal (model.language_model.*): Gemma4ForCausalLM would not match its keys and
        # would silently initialise the decoder at random, so load it whole and keep only the text decoder
        full = Gemma4ForConditionalGeneration.from_pretrained(GEMMA, dtype=torch.bfloat16, attn_implementation="eager")
        body = full.model.language_model
        del full
        body.set_attn_implementation("sdpa")  # the audio tower has no SDPA path; the text decoder does
        body.embed_tokens = None  # numeric inputs only: no token ids reach the model
        body.embed_tokens_per_layer = None
        body.get_per_layer_inputs = lambda input_ids, inputs_embeds=None: None
        body.gradient_checkpointing_enable()
        cfg = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0,
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.body = get_peft_model(body, cfg)
        d = body.config.hidden_size
        self.feats = feats
        self.inp = nn.Linear(feats.feat_mean.numel(), d)
        self.head = nn.Linear(d, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.train()  # from_pretrained returns eval mode, which also disables the decoder's activation checkpointing

    def features(self, x: torch.Tensor, x_prev: torch.Tensor) -> torch.Tensor:
        """x (B, L, 112), x_prev (B, 112): the row before each window (itself at a sequence start)."""
        f, _ = self.feats.features(x, self.feats.init_feat_state(x_prev))
        return (f - self.feats.feat_mean) / self.feats.feat_std

    def forward(self, x, x_prev):
        h = self.inp(self.features(x, x_prev)).to(torch.bfloat16)
        out = self.body(inputs_embeds=h, use_cache=False).last_hidden_state
        return self.head(out.float())


def windows_for(seq_len: int, window: int, burn: int):
    """Window starts covering every row; each row is predicted once, after at least `burn` rows of context except
    in the first window."""
    stride = window - burn
    starts = list(range(0, seq_len - window + 1, stride))
    if starts[-1] + window < seq_len:
        starts.append(seq_len - window)
    return starts


@torch.no_grad()
def predict(model, split: Split, idx: np.ndarray, window: int, burn: int, batch: int, device) -> np.ndarray:
    model.eval()
    X = split.X
    out = np.zeros((len(idx), T, 2), np.float32)
    starts = windows_for(T, window, burn)
    jobs = [(i, s) for i in range(len(idx)) for s in starts]
    for a in range(0, len(jobs), batch):
        part = jobs[a:a + batch]
        x = torch.from_numpy(np.stack([X[idx[i], s:s + window] for i, s in part])).to(device)
        xp = torch.from_numpy(np.stack([X[idx[i], max(s - 1, 0)] for i, s in part])).to(device)
        with torch.autocast("cuda", torch.bfloat16):
            p = model(x, xp).float().cpu().numpy()
        for (i, s), pk in zip(part, p):
            lo = 0 if s == 0 else burn
            prev_end = 0 if s == 0 else starts[starts.index(s) - 1] + window
            lo = max(lo, prev_end - s)
            out[i, s + lo:s + window] = pk[lo:]
    return out


def evaluate(model, train: Split, valid: Split, hold: np.ndarray, args, device) -> dict:
    b = np.sort(VALID_B)
    if args.eval_limit:  # smoke tests only
        b, hold = b[:args.eval_limit], hold[:args.eval_limit]
    pb = predict(model, valid, b, args.window, args.burn, args.eval_batch, device)
    res_b = score(pb, np.asarray(valid.Y[b]), np.asarray(valid.M[b]))["wp_mask"]
    ph = predict(model, train, hold, args.window, args.burn, args.eval_batch, device)
    p3 = np.asarray(train.Pa.mm[hold], np.float32)
    return {"B": round(res_b, 5), "train_holdout_p3": soft_wp(ph, np.asarray(train.Y[hold]), p3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--burn", type=int, default=512)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-io", type=float, default=1e-3, help="input projection and head")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--teacher", default="LA16ENS")
    ap.add_argument("--eval-every", type=int, default=0, help="steps between evaluations (0 = only at the end)")
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--eval-limit", type=int, default=0, help="score only the first N sequences of each set (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume-every", type=int, default=0, help="save full adapter training state every N steps")
    args = ap.parse_args()
    if args.resume_every < 0:
        ap.error("--resume-every must be nonnegative")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)

    train, valid = Split("train", "P3", args.teacher), Split("valid", "P3")
    fit, hold = holdout_split(train.n, 400, seed=0)
    hold = np.sort(hold)
    feats = SeqModel(ModelConfig(hidden=8, d_in=0)).to(device)
    fit_feature_stats(feats, train, np.sort(rng.choice(fit, 64, replace=False)), device)
    model = GemmaRegressor(feats, args.rank).to(device)
    io = list(model.inp.parameters()) + list(model.head.parameters())
    lora = [p for p in model.body.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": io, "lr": args.lr_io}], weight_decay=0.0)
    base = [g["lr"] for g in opt.param_groups]
    n_train = sum(p.numel() for p in lora + io)
    print(f"{args.name}: {n_train} trainable params, {len(fit)} fitting seqs", flush=True)

    X, Y, P, Tt = train.X, train.Y, train.Pa.mm, train.Ta.mm
    fd = os.open(train.Xa.mm.filename, os.O_RDONLY)
    log = open(out / "log.jsonl", "a")  # noqa: SIM115 - appended for the whole run
    t0, run_loss = time.time(), 0.0
    resume = out / "resume.pt"
    start = gemma_checkpoint.restore(resume, model, opt, rng, vars(args)) if args.resume_every and resume.exists() else 0
    for step in range(start, args.steps):
        frac = step / args.steps
        scale = min(1.0, frac / args.warmup) if frac < args.warmup else 0.5 * (1 + math.cos(math.pi * frac))
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * scale
        seqs = rng.choice(fit, args.batch)
        starts = rng.integers(0, T - args.window + 1, args.batch)
        sl = [(int(s), int(a)) for s, a in zip(seqs, starts)]
        x = torch.from_numpy(np.stack([X[s, a:a + args.window] for s, a in sl])).to(device)
        xp = torch.from_numpy(np.stack([X[s, max(a - 1, 0)] for s, a in sl])).to(device)
        y = torch.from_numpy(np.stack([Y[s, a:a + args.window] for s, a in sl])).to(device)
        p3 = torch.from_numpy(np.stack([P[s, a:a + args.window] for s, a in sl]).astype(np.float32)).to(device)
        tg = torch.from_numpy(np.stack([Tt[s, a:a + args.window] for s, a in sl]).astype(np.float32)).to(device)
        with torch.autocast("cuda", torch.bfloat16):
            pred = model(x, xp)
        b = args.burn
        loss = weighted_mse(pred[:, b:].float(), y[:, b:], row_w=p3[:, b:, None], target=tg[:, b:].clamp(-2, 2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora + io, 1.0)
        opt.step()
        if args.resume_every and ((step + 1) % args.resume_every == 0 or step + 1 == args.steps):
            gemma_checkpoint.save(resume, model, opt, rng, step + 1, vars(args))
        run_loss += loss.item()
        if step % 200 == 199:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            print(f"step {step + 1}/{args.steps} loss {run_loss / 200:.5f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"{time.time() - t0:.0f}s", flush=True)
            run_loss = 0.0
        if args.eval_every and (step + 1) % args.eval_every == 0 and step + 1 < args.steps:
            rec = {"step": step + 1, "secs": round(time.time() - t0), **evaluate(model, train, valid, hold, args, device)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            model.train()
    rec = {"step": args.steps, "secs": round(time.time() - t0), **evaluate(model, train, valid, hold, args, device)}
    print(json.dumps(rec), flush=True)
    log.write(json.dumps(rec) + "\n")
    log.close()
    torch.save({"inp": model.inp.state_dict(), "head": model.head.state_dict(),
                "lora": {k: v for k, v in model.body.state_dict().items() if "lora_" in k},
                "feat_mean": feats.feat_mean, "feat_std": feats.feat_std, "args": vars(args)}, out / "last.pt")
    (out / "meta.json").write_text(json.dumps({"args": vars(args), "trainable": n_train, **rec}, indent=1) + "\n")


if __name__ == "__main__":
    main()
