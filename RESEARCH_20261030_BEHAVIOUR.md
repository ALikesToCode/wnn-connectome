# Behaviour audit: why averaging fails, where every model is wrong, what the ideal model knows (2026-10-30)

Diagnostic only: no training, no submission, nothing deployed. Every eligible causal student in `runs/` (253
with a `last.pt` that never saw valid B: 166 train-only, 87 fine-tuned on valid A) was run once over all valid
scored rows and cached (`scripts/pool_predict.py`, cache in
`/home/mysterious/storage/scratch/connectome-ensemble-2026-10`). Four checkpoints with an old readout format
did not load. Anything fitted (member calibration, oracle coefficients) is fitted on valid A and scored on B.

## 1. Why the average of 166 train-only students (0.68184) scores below its best member (0.68328)

For one target with metric weights w = |clip(y)|, let member i have weighted prediction sd s_i, metric rho_i and
weighted correlation rho_ij with member j. The equal-weight average scores exactly

    rho_avg = sum_i s_i rho_i / sqrt(sum_ij s_i s_j rho_ij) = Q x D,

with Q the scale-weighted mean member quality and D = sum_i s_i / sqrt(sum_ij s_i s_j rho_ij) >= 1 the diversity
factor (`scripts/ensemble_decomposition.py`, `runs/probes/ensemble_decomposition.json`). The formula ignores the
+-2 prediction clip; it reproduces the clipped metric of the actual averages to 1e-5 and every single B to
8.5e-5.

| Pool (valid B) | Members | Mean member B | Best member B | Mean pairwise corr | Diversity D | Average B |
|---|---|---|---|---|---|---|
| Train-only | 166 | 0.6762 | 0.68328 | 0.9834 | 1.0084 | **0.68184** |
| Train-only, distilled | 91 | 0.6808 | 0.68328 | 0.9944 | 1.0028 | 0.68271 |
| Train-only, label-trained | 75 | 0.6706 | 0.68102 | 0.9755 | 1.0124 | 0.67887 |
| All (adds valid-A fine-tunes) | 253 | 0.6779 | 0.68404 | 0.9858 | 1.0072 | 0.68275 |

- **Averaging works as theory says.** The average sits +0.0057 above the mean member (0.6762 x 1.0084).
- **It cannot reach the best member** because the pool's quality spread is wide (75 label-trained runs with mean
  0.6706, including ablations such as `gru128_n2500` at 0.571, `gru128_sw1` at 0.577, `gru128_n5000` at 0.649)
  while the members agree at 0.983 correlation, so averaging recovers under 1% of the score.
- **Scale plays no part.** Every member's output sd is within +-7% of the median; the average of standardized
  members scores 0.68185.
- **Ranked on A, adding members never pays.** The top-k average is flat for k <= 5 (best k = 3, 0.68329 vs
  0.68322 for k = 1) and then falls steadily to 0.68184 as weaker members join.
- **Distillation removes the diversity that averaging needs.** Students of one teacher correlate 0.998 (ENS6,
  25 runs: D 1.0008, at most +0.0005), 0.994 (LA16, 31 runs) and 0.993 (LA16ENS). Label-trained runs correlate
  0.976 (D 1.012, +0.008), but they start 0.010 lower: their extra disagreement is consistent with fitted
  label noise (the in-bag memorization advantage measured on 2026-10-28 is +0.0165), not with extra signal.
- **What a useful ensemble needs.** To gain +0.005 over members of B 0.683, the members must correlate at most
  0.986 with each other (D >= 1.0073 for many members) or 0.971 for a pair. Today, members at that quality
  correlate 0.994 or more; members that diverge that much are 0.010 weaker.

Selected ensembles (`scripts/pool_ensemble.py`, equal-weight pairs and greedy selection with replacement;
237 of the 253 runs have a clean 400-sequence train holdout):

| Pool, chosen on | Members | B | Train holdout |
|---|---|---|---|
| Train-only, best single by A (`event_control_s0`) | 1 | 0.68322 | 0.67264 |
| Train-only, best pair by A (+ `gru256_la16ens_e6`) | 2 | 0.68427 | 0.67295 |
| Train-only, greedy by A | 9 | 0.68391 | 0.67379 |
| Train-only, greedy by holdout | 13 | 0.68312 | 0.67475 |
| All, best pair by holdout (+ `ftA_gru256_la16ens_ENS6_a0.5_s0`) | 2 | 0.68503 | 0.67398 |
| All, greedy by holdout | 13 | 0.68430 | 0.67534 |
| Oracle on B: best single / pair / greedy (upper bounds) | 1 / 2 / 8 | 0.68404 / 0.68541 / 0.68613 | - |

The best honest selection gains +0.001 to +0.002 B over the best single model; even choosing on B itself
reaches only 0.68613 (+0.003), in line with the diversity bound above.

## 2. Where the models are wrong: together, on the same rows (`scripts/consensus_anatomy.py`)

Each member is calibrated globally on A (one slope and intercept per target), then compared on B with the
calibrated consensus (`runs/probes/consensus_anatomy.json`; numbers are means over both targets).

- **Errors are shared.** With A-calibrated members, mean member squared error = consensus error + member
  disagreement. The consensus's own error is 98.6% of the mean member's error (166 train-only members; 98.8% for
  all 253). Disagreement, the only part averaging can remove, is 1.4%.
- **Members are right or wrong as a block.** Of the B metric weight (|y|), 79.5% sits on rows where at least
  95% of members have the correct sign, 11.6% on rows where at most 5% do, and only 8.9% on split rows. Class 3 has the most nearly-all-wrong (13%)
  and split (14%) weight; quiet rows (no i0 change) more than trade or mid-change rows.
- **Where the shared error sits.** Class 3 carries 49% of the metric weight and 68% of the consensus error
  (class-3 quiet rows alone: 36% of weight, 54% of error). Rows 16-1023 rows after the last i0 event: 45% of
  weight, 62% of error; rows at an i0 event: 21% of weight, 11% of error. Rows with |y| near 3q (q the class
  tick): 34% of weight, 54% of error. Whether the next mid move continues or reverses the last
  one makes no difference: each half has the same share of weight and error.
- **The tested first-half selection does not transfer to the second half.** Picking each B sequence's best member in
  hindsight scores 0.730 (a selection on B itself, not a deployable result). Choosing each
  sequence's member on rows < 10000 and scoring rows >= 10000, scores 0.662, against 0.693 for the consensus and
  0.694 for the best single model by train holdout (`event_control_s0`). This also requires first-half labels,
  which the inference interface never reveals, so it is not a deployable causal router. It does not rule out
  an input-only gate; that separate test is recorded in RESEARCH_20261030_SCORE_GAP_RESULTS.md.

## 3. What the ideal model knows (value of information)

Per-class weighted least squares on A, scored on B: the calibrated consensus plus one future fact (not
available at inference; this measures what is missing, not a model). "Alone" drops the consensus.

| Added fact (future, non-causal) | B alone | B with consensus | Gain over consensus |
|---|---|---|---|
| Class intercepts only | 0.328 | - | - |
| None (calibrated consensus) | - | 0.6820 | - |
| Timing of i0 activity (rows to next event, events in next 16 / 64 rows) | 0.334 | 0.6837 | +0.002 |
| i0 book change over the next 16 rows (22 columns) | 0.397 | 0.6835 | +0.002 |
| i1 book change over the next 16 rows | 0.337 | 0.6824 | +0.000 |
| Realized sequence level (mean y of the sequence) | 0.437 | 0.7123 | +0.030 |
| **i0 book change at the next i0 event (22 columns)** | **0.737** | **0.8399** | **+0.158** |
| Next-event change and timing | 0.751 | 0.8527 | +0.171 |
| All event facts | 0.772 | 0.8538 | +0.172 |

- **The next i0 event carries substantial additional target information.** The 22-column change at the next i0 event, with no history at
  all, scores 0.737, above every causal model. Added to the consensus it gives 0.840: about half of the gap to
  a perfect score is removed by this particular future-informed regression. This is not an additive causal
  attribution or a measurement of how much of that future event was predictable from the past.
- **A fixed 16-row window misses it.** The heavy rows sit in quiet stretches (section 2) where the next event is
  usually more than 16 rows away, so the 16-row future change adds only +0.002 in a linear fit. The nonlinear
  lookahead teachers get more from the same window (LA16 0.743, LA64 0.832) because they can read the first
  change when it does fall inside.
- **Timing alone is worth nothing.** Knowing when the next events happen adds +0.002; knowing what they are adds
  +0.158.
- **Sequence level is the other, smaller part.** The realized per-sequence mean adds +0.030 (section 5: the
  models' predicted levels correlate 0.86 with the realized ones).

## 4. Inside one student (`scripts/neuron_atlas.py`, `gru128_ens6_e6`)

160 B and 160 train-holdout sequences for the unit statistics; unit ablations (output replaced by its mean) on
300 B sequences (`runs/probes/neuron_atlas_gru128_ens6_e6.json`).

- **The representation is low-dimensional.** Participation ratio 10.0 (layer 0) and 7.0 (layer 1) of 128
  units; 39 and 28 principal components hold 90% of the variance.
- **What the units encode.** The strongest single-unit correlations are with the i0 book size (|corr| 0.90 in
  layer 0), time since the last i0 event (0.59), the 256-row event rate (0.56) and i0 returns over 16-1024 rows
  (0.39-0.46). i1 price returns are barely encoded (at most 0.12 in layer 0, 0.06 in layer 1).
- **No unit holds the teachers' extra knowledge.** The largest |corr| of any unit with what a teacher adds over
  the student is 0.06-0.09 for LA16 and ENS6 and 0.12-0.21 for LA64.
- **No unit is critical, and the most useful ones drift.** The largest single-unit ablation costs 0.0015 B
  (layer-1 unit 26); no other costs more than 0.0007. The top layer-1 units (26, 87, 12) are slow (lag-256
  autocorrelation 0.99), encode book size and event activity (a per-sequence regime), and shift between train
  and B by about half a standard deviation (sd 19-23% larger on B).
- **Fine-tuning on valid A barely moves the units**: the median unit correlates 0.98 (layer 0) and 0.97
  (layer 1) with its counterpart in `ftA_ens6base_ENS6_a0.5_s0`; the lowest, 0.95 and 0.80.

## 5. Score anatomy: every causal model has the same profile (`scripts/score_anatomy.py`)

All on B, mean over targets (`runs/probes/score_anatomy.json`). Within-class correlation by tick class; tail sign
error is the |y|-weighted share of rows with |y| >= 2q whose predicted sign is wrong.

| Model | B | Class 0 | Class 1 | Class 2 | Class 3 | Class-3 tail sign error | Level corr | Oracle level |
|---|---|---|---|---|---|---|---|---|
| `gru128_ens6_e6` | 0.6824 | 0.805 | 0.775 | 0.734 | 0.429 | 0.210 | 0.861 | 0.718 |
| `ftA_trlab_s0` | 0.6840 | 0.808 | 0.777 | 0.739 | 0.428 | 0.210 | 0.862 | 0.719 |
| `gru256_la16ens_e6` | 0.6833 | 0.808 | 0.774 | 0.734 | 0.429 | 0.210 | 0.864 | 0.718 |
| `hyb7m_la16ens_e6` (7M hybrid) | 0.6822 | 0.807 | 0.774 | 0.732 | 0.427 | 0.210 | 0.862 | 0.718 |
| ENS6 teacher (written) | 0.6830 | 0.805 | 0.775 | 0.735 | 0.430 | 0.209 | 0.861 | 0.719 |
| LA16 teacher (16-row lookahead) | 0.7427 | 0.854 | 0.832 | 0.791 | 0.539 | 0.172 | 0.883 | 0.771 |
| LA64 teacher (64-row lookahead) | 0.8317 | 0.911 | 0.905 | 0.868 | 0.702 | 0.117 | 0.919 | 0.850 |

- **Size and architecture change nothing.** A 7M-parameter hybrid, a GRU256 and a 227k-parameter GRU128 score within
  0.002 of each other and have the same class profile: class 3 is 49% of the metric weight and scores 0.43;
  21% of its tail weight has the wrong sign, twice the 10-11% of the other classes.
- **The class-3 residual is the next move.** In class 3 the label residual correlates 0.16 (target 0) and
  0.22 (target 1) in absolute value with the sign of the next i0 mid move, and at most 0.05 with any causal
  signal in the atlas dictionary (the largest is row position).
- **Seeing ahead fixes class 3 first.** LA16 lifts class 3 to 0.54 and LA64 to 0.70, and cuts its tail sign
  errors to 17% and 12%. On one class-3 B sequence (index 742, rows 10849-11648,
  `runs/probes/trace_class3.json`) the student's window correlation is 0.47 and LA16's 0.79.

## What this means for training

The tested models share a large blind spot associated with the direction and size of the next i0 book move,
worst in class-3 quiet stretches long after the last event. Their shared teacher/objective history limits the
independence of these models. The observed ensemble decomposition bounds what averaging these members removes;
98.6% shared squared error is not 98.6% irreducible noise. Failed architectures and weak linear probes do not
establish a universal causal ceiling. A useful new predictor must recover information beyond these fitted
functions on held-out data. The future-event and sequence-level oracles identify associations to investigate,
not deployable signals or known attainable scores.
