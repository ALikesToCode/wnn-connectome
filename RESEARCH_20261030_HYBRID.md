# Modern hybrid architecture: does it raise the causal ceiling? (pre-registered 2026-10-30)

Every causal model so far lands at B 0.683-0.684 (GRU128/192/256, LSTM, minGRU, causal TCN, GRU + local
attention). The user's hypothesis is that the architecture is what is missing, and that 2025-2026 LLM designs
(Kimi K3 / Kimi Linear, LFM2-LFM3, Qwen3-Next) may teach something new. This test trains one large causal model
built from those blocks with no CPU limit. It decides whether architecture can raise the causal ceiling at all;
only if it can is a CPU-sized version or distillation worth building.

## Model (connectome/hybrid.py, `--rnn hybrid`)

Input as production (112 raw + 112 differences, standardised, Linear 224->256 + SiLU), then eight blocks of
width 256 in the pattern `cgcscgcs`, each a sequence mixer plus a SwiGLU MLP (ratio 3) with sandwich RMSNorm
(LFM3), final RMSNorm, linear head. 7,033,258 parameters (31x GRU128, 8x GRU256).

- `c` gated short convolution (LFM2/LFM3): input and output gates around a causal depthwise conv, kernel 7.
- `g` gated delta rule (Gated DeltaNet, the scalar-decay form of Kimi Delta Attention): 4 heads of 64,
  matrix state per head, short conv on q/k/v, L2-normalised q/k, decay timescales initialised from ~1,000
  rows to ~1 row across heads, per-head RMSNorm and SiLU output gate. Trained with an exact chunkwise (WY)
  form, tested equal to the step recurrence.
- `s` sliding-window attention (LFM3): 4 heads, 256-row window, QK-RMSNorm, RoPE, sigmoid gate per head.

Not included: Kimi K3's Gated MLA global attention and Attention Residuals, and MoE. Early rows score as well
as late rows (NOTES.md), so attention beyond 256 rows is not expected to matter; the delta rule carries long memory.

## Run (seed 0, one arm)

`hyb7m_la16ens_e6`: `--rnn hybrid --layers 1 --hidden 256 --d-in 256 --hybrid cgcscgcs --hybrid-heads 4
--hybrid-window 256 --hybrid-conv 7 --hybrid-mlp 3 --distill LA16ENS --distill-alpha 1.0 --epochs 6
--row-weight 1.0 --p-name P3 --lr 1e-3 --amp bf16 --seed 0`; batch 128, 1,000-row chunks, 400-sequence
holdout as every student. Activation checkpointing per block (memory only). Differences from the GRU
controls, fixed before the run: lr 1e-3 instead of 2e-3 (transformer-style blocks) and bf16 autocast (the
delta-rule core stays fp32).

Controls, same LA16ENS target and recipe: `gru128_la16ens_e6` (B 0.68167) and `gru256_la16ens_e6`
(B 0.68328, the best single causal model). References: ENS6 0.68297, ENS6R 0.68375. All are scored with
scripts/holdout_eval.py (B with the true mask and the 400-sequence train holdout) on `last.pt`.

## Gate (fixed before running)

- **Architecture raises the ceiling**: B >= 0.68528 (GRU256 + 0.002) and holdout >= GRU256's. Next: a
  CPU-sized hybrid, the hybrid as a teacher-ensemble member, and a second seed.
- **Ruled out at this scale**: B within +-0.001 of GRU256. Stop architecture work.
- In between: one more seed before any decision.

## Prediction (before running)

B 0.6825-0.6845, central 0.6835 (GRU256 level); the gate fails.

## Results

Pending.
