# Is size the missing ingredient? Large causal models and fine-tuned LLMs (pre-registered 2026-10-31)

Every causal model so far lands at valid B 0.682-0.684: GRU128/192/256, LSTM, minGRU, a causal TCN, a GRU with
local attention, and the 7.0M hybrid of 2025-2026 LLM blocks (`RESEARCH_20261030_HYBRID.md`, B 0.68217). First
place on the public board is 0.67450; we are at 0.66442. The user's question: can a much larger model, or a
fine-tuned LLM (Gemma, Gemini), reach first-place level on this data? This is a measurement of what is possible,
not a submission candidate; nothing here is exported or uploaded to the competition.

## Win-level target

The seven-point local-to-public fit (`reports/2026-10-31-research-report`, public = 1.100 x all-valid - 0.0968
for train-only models) puts public 0.6745 at all-valid 0.7012. Train-only models score all-valid about 0.0065
above B (gru128_ens6e6 0.68938 / 0.68236; hyb7m 0.68848 / 0.68217), and the all-valid fine-tune adds about
+0.0024 public (0.66162 -> 0.66404). A train-only model therefore needs **B >= 0.692** (about +0.009 over the
best single, gru256_la16ens_e6 at 0.68328) to indicate first-place level. This mapping is an extrapolation.

## Arm A: from-scratch causal transformers on all training rows (RTX 5090)

Attention-only stacks from `connectome/hybrid.py` (pattern of `s` blocks only): sliding-window attention with a
1,000-row key/value window carried across 1,000-row chunks, QK-RMSNorm, RoPE, a sigmoid gate per head, SwiGLU
(ratio 3), sandwich RMSNorm, input Linear(224 -> d) over the production inputs (112 raw + 112 differences). On
CUDA the window mask now runs through compiled FlexAttention (`window_attention_cuda`, equal to the masked SDPA
within 2e-5 in `tests/test_hybrid.py`); the masked SDPA path stored every score matrix and ran out of 24 GB.

| Arm | Width x blocks | Heads | Parameters |
|---|---|---|---|
| tfS | 384 x 6 | 6 | about 11.5M |
| tfM | 640 x 10 | 10 | about 53M |
| tfL | 1024 x 16 | 16 | 218,667,266 |

Recipe as the hybrid and GRU controls except where noted: LA16ENS target with alpha 1, P3 row weights, bf16
autocast, seed 0, 1,000-row chunks, all 10,207 fitting sequences (204M rows per epoch), the standard 400-sequence
train holdout. Batch 32 sequences instead of 128: at 128 the carried key/value cache of tfL alone is ~16 GB.
Learning rates fall with width (tfS 6e-4, tfM 4e-4, tfL 3e-4), warm-up 3% and the trainer's schedule. Epoch counts
are set by measured throughput (an addendum records them before each launch); every epoch logs B and the
holdout, so the trajectories are comparable even where the totals differ. Scored with `scripts/holdout_eval.py`
(B with the true mask, holdout with P3) on `last.pt`.

### Addendum, schedule (measured before launch)

tfL measured 2.38 s per batch-32 step on the RTX 5090 (200 steps in 475 s after compilation), so one pass over the
204M fitting rows (6,380 steps) takes about 4.2 hours. Fixed schedule: **tfS 4 epochs, tfL 2 epochs, tfM 3
epochs**, run in that order by `runs/scale_ladder_20261031/ladder.sh` (about 15 hours), each followed by
`scripts/holdout_eval.py --batch 16`. Because the epoch counts differ, the per-epoch B and holdout logs are part
of the result, and a gate failure at tfL's second epoch does not by itself exclude longer training.

## Arm B: Gemini 3.5 Flash-Lite supervised fine-tuning (Vertex AI, free-trial credit)

`scripts/gemini_sft_data.py` writes one text example per causal row: rows r-3..r0 and the means of the last
16/64/256/1,024 rows, all 112 features as z-scores x10 (integers, clipped to +-99), about 2,050 tokens. The answer
is both targets x100 as integers. 35,000 training rows from the 10,207 fitting sequences (rows >= 99, sampled in
proportion to P3), 500 validation rows from the 400-sequence train holdout, 5,000 evaluation rows uniform over
the true scored rows of valid B (937 sequences). Seed 0. `scripts/gemini_sft_job.sh` tunes `gemini-3.5-flash-lite`
for one epoch with adapter size 16 on the `us` endpoint (about 70M training tokens, about $210 of the ~$318
trial credit; a free-trial account cannot be charged beyond its credit).

`scripts/gemini_sft_eval.py` asks each evaluation row greedily and for 8 samples at temperature 1 (the sample
mean estimates the conditional mean; greedy returns the mode). Reported on identical rows: tuned Gemini (greedy,
mean), the untuned base model on the first 1,000 rows, and ENS6 (the causal teacher ensemble, B 0.68297). The
difference to ENS6 has a 95% sequence-bootstrap interval. Local controls on the same numeric inputs (ridge and an
MLP fitted on the same 35,000 rows) separate the text representation from the model.

Subset scores are noisier than full-B scores and are compared only within this arm.

## Arm C (addendum before fitting): Gemma 4 as a pretrained backbone

Gemma 4 E2B base weights (public, Apache-style Gemma terms) with numeric input embeddings and a regression head,
fine-tuned on the same target, against the same architecture from random initialisation. Its input path, window
and budget are fixed in an addendum before it runs. The rules allow public pretrained models without external
market data; whether a web-text LLM qualifies is unconfirmed, which does not matter for a measurement.

### Addendum, arm C specification (fixed before fitting)

`scripts/gemma_backbone.py`: Gemma 4 E2B base (`unsloth/gemma-4-E2B`, the ungated mirror of the Google release),
text decoder only (35 layers, width 1536, 512-row sliding attention with periodic global layers). The checkpoint
is multimodal, so it loads through `Gemma4ForConditionalGeneration` and keeps `model.language_model`; a check
confirmed decoder tensors equal the checkpoint (loading through `Gemma4ForCausalLM` silently initialised them at
random). Inputs: the production 224 features standardised as SeqModel, Linear(224 -> 1536) as input embeddings;
token and per-layer token embeddings are removed and the per-layer inputs use only the context projection. Zero-
initialised linear head on both targets. LoRA rank 64 (alpha 64) on q/k/v/o/gate/up/down, 2e-4; input projection
and head 1e-3; AdamW without decay, 3% warm-up then cosine, gradient clip 1.0, bf16 autocast, activation
checkpointing. Loss: train.weighted_mse with P3 row weights and the LA16ENS target on rows 512-2,047 of random
2,048-row windows from the 10,207 fitting sequences. 3,500 steps of 8 windows (about 57M tokens, 43M supervised
rows, about 21% of one pass), measured at about 1,000 tokens/s while sharing the GPU (16 s per step), so the
budget is set by time rather than data. Evaluation slides 2,048-row windows with stride 1,536 over all of valid B
and the 400-sequence holdout. It runs after tfL and before tfM.

The data budget is smaller than arm A's, so the reference is the measured GRU data-scaling curve (2,500 sequences
B 0.66187; 5,000 B 0.67241; ~9,500 B 0.67511). Gate for arm C: B >= 0.68528 means a pretrained LLM backbone
helps even at a fifth of the data; below 0.6750 at this budget it is not a path within the competition window.
Prediction: B 0.670-0.680.

## Gates (fixed before any result)

- **Win-level**: any arm reaches B >= 0.692 (train-only). Then distilling that model into the CPU budget becomes
  the main project.
- **Scale helps**: the best arm A model reaches B >= 0.68528 (GRU256 + 0.002) with holdout >= 0.67061.
- **Scale ruled out at this budget**: tfL within +-0.001 of GRU256 or below it.
- **Gemini**: tuned Gemini within 0.01 of ENS6 on the same rows would make the text route worth scaling;
  otherwise it is closed. If the local controls match Gemini, the representation limits it, not the model.

## Predictions (before running)

- Arm A: B 0.681-0.685 for all three, central 0.6835; larger models fit the teacher better and generalise no
  better (the hybrid pattern). No arm reaches 0.692.
- Arm B: ENS6 about 0.68 on the evaluation rows; tuned Gemini mean 0.35-0.55, greedy lower; the base model near 0.
  The ridge/MLP controls on the same 35,000 rows score within about 0.05 of Gemini.

## Arm B result (2026-10-31): gate fails, text route closed

Cloud Run execution `connectome-gemini-eval-6c9f535-first` finished at 09:00 UTC
(`gs://wnn-train-5ec54b60/runs/gemini_sft_20261031/`, copies of both result files in
`runs/gemini_sft_20261031/`). Each model is scored against ENS6 on the rows it answered.

| Model | Rows asked | Rows parsed | ENS6 on those rows | Gemini greedy | Gemini mean of 8 | Mean minus ENS6, 95% interval |
|---|---|---|---|---|---|---|
| Tuned Gemini 3.5 Flash-Lite | 5,000 | 2,021 | 0.63501 | 0.13594 | 0.18030 | [-0.517, -0.393] |
| Base Gemini 3.5 Flash-Lite | 1,000 | 966 | 0.69487 | 0.05931 | 0.10034 | [-0.679, -0.512] |

On all 5,000 rows, ridge and an MLP fitted on the same 35,000 numeric rows score 0.60883 and 0.62798 against
ENS6 0.67892 (`local_controls.json`, reproduced on Kaggle). Tuned Gemini is about 0.45 below ENS6, below its
predicted 0.35-0.55, and far below a ridge on the same inputs, so the model, not the text representation,
limits it. Only 2,021 of 5,000 tuned rows returned a parseable answer (5,864 recorded request errors), so its
rows are a subset; the gap is too large for coverage to explain. The gate (within 0.01 of ENS6) fails: close
the fine-tuned-LLM text route. Arms A (tfL, tfM) and C (Gemma) have not run: the trial GCP project has no usable
GPU quota and the Kaggle worker (2 x T4, 19.5 GiB disk) cannot hold the bf16 full-data package. tfS ran two of
its four local epochs before it was stopped (B 0.67622, then 0.67827).

## Addendum (2026-10-31, before running): finish the two stopped arm-A trajectories

The scale gates above were never decided. tfS stopped after 2 of its 4 epochs while still rising (B 0.67622, then
0.67827), and `gru256_la16ens_e6` was still rising at its last epoch (B 0.68291 -> 0.68328, trainer hold_all
0.46203 -> 0.46234). The 0.682-0.684 plateau across architectures is explained for the ENS6 students (their
distillation loss falls to 0.0018, so they copy ENS6, B 0.68297), but not for LA16ENS students, which cannot copy
a teacher that sees 16 future rows (loss stays near 0.26). These two runs decide whether size or length still helps.

1. `tfS_la16ens_c2`: `--init runs/tfS_la16ens/last.pt` (end of its second epoch), 2 epochs at lr 3e-4 (the
   original cosine was at 2.9e-4 when epoch 3 began), otherwise the ladder recipe above, seed 1. No resume.pt was
   saved, so AdamW moments restart with a 3% warm-up: this approximates, not reproduces, the original epochs 3-4.
2. `gru256_la16ens_c6`: `--init runs/gru256_la16ens_e6/last.pt`, 6 more epochs at lr 1e-3 (half the original
   peak), batch 128, otherwise the original recipe, seed 1. A warm restart: it measures more training on the same
   target, restart effect included.

Each epoch logs B and hold_all; the final checkpoints are scored with `scripts/holdout_eval.py` (B with the true
mask, holdout with P3). Gates are the parent's: scale helps at B >= 0.68528 with holdout >= 0.67061, win level at
B >= 0.692. Deployability is already measured: two-layer GRU192 28.72 us/row (about 43 scorer minutes,
`NOTES.md:786`), two-layer GRU256 72.5 us/row (over budget, `NOTES.md:1167-1169`), so a GRU256 or tfS gain is a
teacher gain that reaches a submission only through distillation into a GRU128-192 student.

Predictions: tfS final B 0.6805-0.6835 (central 0.682); GRU256 continuation 0.6833-0.6850 (central 0.6840);
neither reaches 0.692. Decisions: if either passes "scale helps", it becomes a causal teacher (alone and averaged
with ENS6) for a GRU128/192 student tested on B and holdout. If only the GRU256 continuation gains, length, not
attention, is the lever, and the deployable student is retrained longer. If both end within 0.001 of where they
started, size and length are closed as levers at this data size.

### Result 1 (2026-10-31): the GRU256 continuation overfits; more epochs are not a lever

`gru256_la16ens_c6` ran its six epochs alongside tfS on the same GPU. Start: `gru256_la16ens_e6`, B 0.68328,
trainer hold_all 0.46234, holdout P3 0.67061, train loss 0.2613.

| Epoch | Train loss | B | Trainer hold_all |
|---:|---:|---:|---:|
| 1 | 0.27027 | 0.68116 | 0.46077 |
| 2 | 0.26797 | 0.68173 | 0.45918 |
| 3 | 0.26100 | 0.68177 | 0.46014 |
| 4 | 0.25234 | 0.68192 | 0.45781 |
| 5 | 0.24379 | 0.68120 | 0.45783 |
| 6 | 0.23833 | **0.68071** | 0.45700 |

`holdout_eval` on the final checkpoint: B 0.68071, holdout P3 **0.66489**. Against the start: B -0.00257,
hold_all -0.00534, holdout P3 -0.00572, while the training loss fell by 0.023. The restart at lr 1e-3 cost about
0.002 B in its first epoch, and annealing to zero never recovered it: the model kept fitting its training
sequences better and every held-out measure fell. Six epochs had already reached this model's best
generalization on the LA16ENS target.

Gate "scale helps" (B >= 0.68528 with holdout >= 0.67061): fails. The prediction (0.6833-0.6850) was wrong in
direction: more training on the same target lowers both B and holdout. Length is closed for GRU256; the
size question waits for tfS.

### Result 2 (2026-10-31): tfS ends below GRU256; attention at 11.6M parameters is not ahead

`tfS_la16ens_c2` ran tfS's third and fourth epochs (the continuation's epochs 0 and 1) alongside the GRU256
continuation; training ended at 15:05 UTC and scoring at 15:07. Start: `runs/tfS_la16ens/last.pt`, the end of its
second epoch, B 0.67827, trainer hold_all 0.45177, train loss 0.29214; its holdout P3 was never measured.
11,612,966 parameters (`runs/tfS_la16ens_c2/meta.json`).

| Epoch | Train loss | B | Trainer hold_all |
|---:|---:|---:|---:|
| 1 | 0.33406 | 0.67622 | 0.44395 |
| 2 | 0.29214 | 0.67827 | 0.45177 |
| 3 (continuation epoch 0) | 0.28382 | 0.67987 | 0.45561 |
| 4 (continuation epoch 1) | 0.27825 | **0.68047** | 0.45792 |

Epochs 1-2 are the original run (`runs/tfS_la16ens/log.jsonl`: seed 0, peak lr 6e-4); epochs 3-4 are the
continuation (`runs/tfS_la16ens_c2/log.jsonl`: seed 1, AdamW restarted with a 3% warm-up to lr 3e-4, then decaying
to zero). `holdout_eval` on the final checkpoint: B 0.68047, holdout P3 **0.66991**
(`runs/finish_scale_20261031/holdout.jsonl`). Against the start: B +0.00220, hold_all +0.00615, train loss
-0.0139. Unlike GRU256's, this restart cost nothing visible: B rose in the continuation's first epoch.

Gate "scale helps" (B >= 0.68528 with holdout >= 0.67061): fails on both parts, B by 0.00481 and holdout by
0.00070. The prediction (0.6805-0.6835, central 0.682) missed low: 0.68047 is 0.00003 under the bottom of the
range and 0.0015 under its centre. tfS ends 0.00281 below GRU256's starting point (B 0.68328), so attention at
11.6M parameters is not ahead of GRU256 on this target. Its holdout P3 is 0.0007 below GRU256's 0.67061 and 0.0050
above the overfit GRU256 continuation (0.66489): on the train holdout it generalizes about as well as GRU256, and
its deficit is on B.

B still rose in the fourth epoch (+0.00060, hold_all +0.00231), so a longer tfS stays untested. That epoch ended
with the learning rate annealed below 1e-7 (`runs/tfS_la16ens_c2/stdout.log`), so part of its rise is the anneal
itself. The rule that would close size and length (both runs within 0.001 of their start) does not fire: GRU256
moved -0.00257 and tfS +0.00220. Neither decision path of this addendum triggers, since no run passed the gate and
the GRU256 continuation did not gain, so it yields no new teacher and no longer student run. The parent's "scale
ruled out at this budget" gate needs tfL, which never ran: above 11.6M parameters the size question stays open.

### Addendum 2 (2026-10-31 19:33 UTC, pre-registered; commit bc59623): is tfS a useful seventh teacher member?

Result 2 left "a longer tfS" open, but tfS reaches a submission only through a teacher, and the GRU teachers
correlate 0.995-0.999 with each other. Before spending GPU hours on more tfS epochs, one diagnostic decides
whether the attention model adds anything a GRU does not, as a member beside ENS6.

Inputs (all fixed, nothing is trained): the ENS6 cache (`data/valid/ENS6.npy`), `runs/tfS_la16ens_c2/last.pt`
(B 0.68047), and the control `runs/gru256_la16ens_e6/last.pt` (B 0.68328, same LA16ENS target, a GRU). Blend
`(1-w)·ENS6 + w·member` at the fixed weight w = 1/7 (an equal seventh member), with w = 0.25 reported beside it
and not used for the decision. Scored on B with the true mask and on A-unlinked B (`runs/probes/chain_ids_m2.npy`),
plus the weighted correlation of each member with ENS6 on B scored rows.
Script: `runs/tfS_member_20261031/member_blend.py`.

Gate, both required: (1) ENS6 + tfS at w = 1/7 gains at least +0.0010 over ENS6 on B and at least +0.0008 on
unlinked B; (2) it beats ENS6 + GRU256 at the same weight by at least +0.0005 on B. If both pass, run tfS for 4 more
epochs (continuing from `tfS_la16ens_c2`, seed 2, lr 3e-4, 3% warm-up) and repeat this diagnostic on the result
before any student is distilled. If either fails, a longer tfS is closed as a teacher route and no further GPU run is
started tonight.

Prediction: ENS6 + tfS +0.0003 (range 0 to +0.0008), ENS6 + GRU256 +0.0004; tfS-ENS6 correlation 0.97-0.98, below
GRU256-ENS6. The gate fails on (1). Precedent: a TCN member added +0.0001 (`NOTES.md:109-112`).

**Result (19:41 UTC): fails on (1); a longer tfS is closed as a teacher route.** `runs/tfS_member_20261031/result.json`.
ENS6 alone: B 0.68297, A-unlinked B 0.68792 (937 / 826 sequences). ENS6 + tfS at w = 1/7: B 0.68300 (+0.00003),
unlinked 0.68797 (+0.00005); at 0.25: 0.68294. ENS6 + GRU256 at 1/7: B 0.68342 (+0.00045), unlinked 0.68841
(+0.00049); at 0.25: 0.68366. Correlation with ENS6 on B scored rows: tfS 0.99536, GRU256 0.99524, so the attention
model is no more diverse than a GRU on this target, and a GRU256 member adds more than it. The prediction (+0.0003,
correlation 0.97-0.98) was too optimistic on both. No further tfS training.
