---
title: "Wunder Fund Alpha Connectome — Research Report"
subtitle: "Methods, results, negative results and open problems, 25–31 October 2026"
author: "Abhyudaya Baiju Tharakan · team alikestocodes"
date: "31 October 2026"
lang: en-GB
---

> **Confidential until 15 November 2026.** The competition rules forbid sharing code, models or detailed
> strategy publicly, or privately with other participants, before the competition ends. This report is an
> internal research record. Do not post or forward it.
>
> **Status at writing.** Best public score **0.66442**; rank **87 of 5,613** (submission page,
> 31 October 01:41 UTC). First place was **0.67450** at the last successful leaderboard retrieval
> (29 October 11:01 UTC); retrievals on 31 October at 03:18 and 03:29 UTC failed with HTTP 500 from the
> organiser's API (`leaderboard_retrieval_20261031.json`). No research candidate is currently qualified
> for upload; the best submission is unchanged.
>
> **Provenance.** Every number below comes from a committed record in the private `wnn-connectome`
> repository: `NOTES.md` (chronological log), `RESEARCH_*.md` (pre-registered protocols and results),
> `DIAGNOSIS.md`, `TECHNICAL_REPORT.md` (30 October draft, superseded by this report) and run receipts
> under `runs/`. Figures are regenerated from `data.json` by `make_figures.py`; each dataset in `data.json`
> cites its source line. Leaderboard and submission times are UTC; research file names and commit dates
> use Indian Standard Time (UTC+5:30), so the "31 October" research files ran on the evening of
> 30 October UTC. An independent read-only check of about 400 numbers against these records preceded
> publication; its corrections are included.

# Abstract

We forecast two anonymised price indicators of one instrument from a stream of limit-order-book features,
one row at a time, on a single CPU core, scored by a pooled weighted Pearson correlation on a hidden
subset of rows. In seven days we went from the organisers' baseline (public 0.59353) to **0.66442**, about
1.5% below first place. A plain two-layer GRU on raw inputs and their differences already scored 0.64861.
Over that GRU, three ideas produced essentially all further progress: weighting training rows by a learned
probability that the row is scored; distilling the GRU from causal ensemble teachers whose members had
themselves learned from teachers allowed to see future rows; and fine-tuning on the validation period. We
also ran about fifty other controlled, mostly pre-registered comparisons across teachers, architectures,
objectives, features, training procedure, adaptation and ensembling. None cleared its promotion gate, and
almost all moved the local score by less than ±0.002. Diagnostics locate the remaining error: half of the
metric weight and two-thirds of the error sit in the coarsest tick-size class, and the largest part of it
on quiet rows, where the model must anticipate the direction and size of the next price event before any
input changes. Knowing that next event would lift the score from 0.682 to 0.840, but no causal model we
trained recovers much of it. The latest round found that, for one fixed learner, raw features predict the
size of the next event beyond the frozen recurrent state — a verified positive result — yet a fixed linear
readout of that signal does not improve the competition metric.

# 1. Key results

| Quantity | Value | Source |
|---|---:|---|
| Best public score | **0.66442** (`gru128_ens6_ftall_s2`) | submission page, 31 Oct |
| Public rank | 87 / 5,613 | submission page, 31 Oct 01:41 UTC |
| First / third place (29 Oct) | 0.67450 / 0.67387 | `RESEARCH_20261029_FIRST.md` |
| Gap to first | 0.01008 | derived |
| Organisers' baseline | 0.59353 public; 0.61705 all-valid | leaderboard table |
| Best production analogue, local | valid B **0.68376** (fine-tune seed 0), 0.68384 (fine-tune seed 1), both on base seed 0 | `NOTES.md` |
| Submissions used | 23 (21 scored, 2 timed out) | submission page |
| Research records | `RESEARCH.md` plus 30 protocol, audit and review files; 13 separate result files | repository |
| Training runs with saved metadata | 306 (360 run directories) | `runs/` |
| Commits / automated tests | 319+ / 1,765 passing | `git log`, `pytest` |

**Main findings.**

1. **Four steps made the public score over a plain GRU (0.64861).** Mask-weighted rows (+0.00515
   public); distillation from causal ensemble teachers (+0.00786 over two steps: an LSTM student of the
   label-trained T12 ensemble, then a GRU student of ENS6, whose members learned from lookahead teachers —
   both steps also changed architecture, so they are not isolated distillation ablations); validation
   fine-tuning (+0.00242); and the best of three seeds (+0.00038). Figure 2.
2. **Nothing else has moved the score.** Across 51 catalogued controlled comparisons, no change that was
   not adopted gained more than +0.0016 against its matched control, and most effects lie inside the
   ±0.0007 seed-to-seed spread. Figure 6.
3. **The error is concentrated and specific.** Tick class 3 holds 48.9% of the metric weight and 67.9% of
   the residual error, with within-class correlation 0.43 against 0.73–0.81 elsewhere. Figure 7.
4. **The missing information is the next price event.** Adding the true change at the next i0 event to
   the calibrated causal consensus lifts B from 0.682 to 0.840; timing alone adds 0.002. Figure 8.
5. **Better teachers do not make better students.** Teachers that see 8 to 256 future rows score 0.715 to
   0.935, but their causal students peak at L = 32 (B 0.68080) and fall afterwards. Figure 4.
6. **Averaging cannot help much.** Our models share 98.6% of their squared error; the average of 166
   members (0.68184) is below the best member (0.68328). Figure 9.
7. **Latest round.** For one fixed learner, raw causal features improve prediction of the next event's
   size beyond the frozen state (verified on two research-exposed cohorts), but the fixed downstream
   calibration lowers the competition metric. Figure 12.

![Public score of every scored submission, in upload order. Blue: new best; grey: not a new best; ×: two-model pairs that timed out at 61m57s while scored concurrently. The organisers' baseline (0.59353) and a zero-prediction timing probe are off-scale and omitted.](figures/fig01_public_progression.svg)

# 2. The competition

## 2.1 Data

| Split | Sequences | Rows | Labels | Scoring mask |
|---|---:|---:|---|---|
| Train | 10,607 | 212 million | yes | no |
| Validation | 1,873 | 37.5 million | yes | yes (`is_scored`) |
| Test (hidden, run by the platform) | 1,970 | 39.4 million | hidden | hidden |

Each sequence has 20,000 rows of 112 float32 features: two instruments (i0, i1), each with 22 price-like and
22 volume-like book columns plus 4 trade-price and 4 trade-volume columns, and eight unexplained columns
(a0–a7). Targets t0 and t1 are two undisclosed indicators of the future price movement of i0.

## 2.2 Metric

For each target separately, on rows where `is_scored` is true:

$$y_i = \mathrm{clip}(t_i,-2,2),\quad \hat y_i = \mathrm{clip}(p_i,-2,2),\quad w_i = |y_i|,\qquad
\rho_w = \frac{\sum_i w_i (y_i-\bar y_w)(\hat y_i-\bar{\hat y}_w)}{\sqrt{\sum_i w_i (y_i-\bar y_w)^2 \sum_i w_i(\hat y_i-\bar{\hat y}_w)^2}}.$$

The score is the mean of the two correlations, with moments pooled across all sequences. Our
implementation reproduces the organisers' baseline score (0.617052) exactly; feeding clipped labels as
predictions scores exactly 1. Because the weight is the absolute target, large moves dominate, and
because the mask is hidden at test time, the model must predict every row as if it counted. A score of
0.68 is a correlation, not 68% accuracy.

## 2.3 Constraints and rules

- **Causal and stateful.** `predict()` is called once per row, in order, with only `seq_ix`,
  `step_in_seq`, a warm-up flag and the 112 features. State must reset between sequences; sequences may
  not be joined, and `seq_ix` is shuffled. The first 99 rows are unscored warm-up.
- **Compute.** One vCPU (AMD EPYC 9224) and 60 minutes for 39.4 million rows, including about 2m52s of
  harness overhead: roughly 87 µs per row. Archive at most 20 MB.
- **Data.** Only the supplied train and validation files.
- **Submissions.** Five per UTC day. Final ranking is re-scored on a separate hidden dataset; the team
  leader chooses the final submissions.
- **Teams.** Up to five members; creating, joining or merging closes **1 November 2026, 23:59 UTC**, and
  joins are final. Private sharing between participants before a merge is forbidden.
- **Deadline.** Final submissions close **15 November 2026**. Top-eight prize verification needs
  reproducible seeded training code and a 2–8 page report (official rules page, read 25 October; not
  archived in the repository).

## 2.4 What the data looks like

1. **Targets change only on i0 price events.** P(target changes | no i0 price change) is exactly 0; i0
   prices change on about 29% of rows. Holding the forecast constant between events nevertheless destroys
   the score (0.678 → 0.589): information arriving between events, mostly from i1, moves the forecast.
2. **i1 leads.** Dropping i1 costs 0.011; dropping a0–a7 costs 0.0009.
3. **Columns are anonymised mixtures, not ordered levels.** Within an 11-column price block all columns
   change on the same rows and predict each other with R² 0.977–0.9995. Index 0 is not necessarily the best
   bid; physical order-flow formulas cannot be applied directly.
4. **Four tick-size classes.** Targets lie on a lattice with step q ∈ {0.125, 0.241, 0.469, 0.657}. The
   class is recoverable from the 99 warm-up rows with 99.8% accuracy. The coarsest class carries about half
   of the metric weight.
5. **Smooth targets.** Autocorrelation 0.97 at lag 1, 0.58 at lag 64, 0.05 at lag 1,024.
6. **Period shift.** A classifier separates train from validation sequences with AUC 0.979, mainly
   through event density (i0 price-change rate 0.19 in train versus 0.29 in validation).
7. **Recording chains.** About 17–30% of sequences are consecutive cuts of longer recordings. Later
   analyses group such chains in bootstraps and partitions; the earliest results used per-sequence
   bootstraps.
8. **The scoring mask.** About 10% of rows are scored (1–39% per sequence), in bursts tied to trade
   activity and a2/a3. A causal GRU (P3) predicts it with AUC 0.947; future inputs add nothing over P3,
   and the mask is independent of the target values given P3.
9. **The future is extremely informative.** A convolutional model that sees L future rows scores 0.715
   (L = 8) to 0.935 (L = 256) and 0.990 when centred on ±512 rows, against 0.674 with no future rows.

# 3. Evaluation methodology

**Partitions.** Validation is split into halves A (936 sequences) and B (937). Anything fitted on
validation data — the mask model, readouts, blend weights, fine-tunes — uses A only; B is scored. A
400-sequence train holdout, never used for fitting, is scored with P3 as a soft mask; since 29 October its
two 200-sequence halves serve as a screening cohort and a reserved confirmation cohort. Fitting pools are
purged of any recording chain that touches an evaluation cohort.

**Uncertainty.** Paired differences get whole-chain bootstrap intervals with 10,000 shared draws.
Correlations are always computed from pooled moments, never averaged per sequence or chain. Seed-to-seed
spread for one recipe is about 0.0004–0.0007 locally (ENS6 seeds: B 0.68236 / 0.68202 / 0.68169) and
0.0004 publicly (0.66403–0.66442).

**Pre-registration.** Since 27 October every experiment's arms, controls, budget, prediction and
pass/fail gate were committed before any result was seen. Typical gates: +0.002 B to promote a train-only
model; +0.0015 paired three-seed mean to replace the production recipe; no train-holdout loss beyond
0.0005; nonnegative all-row change. Results that failed were recorded and not rescued by changing the
rule afterwards. Later experiments added source and artifact hashes, exclusive output directories and an
independent re-computation of every reported interval.

**Local-to-public transfer.** Across seven train-only submissions, public = 1.100 × all-valid − 0.0968
(r = 0.957; Figure 3). Effects transfer unevenly: mask weighting moved the public score 3.5 times more than
the local one, valid fine-tuning 1.7–2.4 times, and readout heads about −0.03 times (local +0.0015,
public −0.00005).

![Local all-validation score against public score for the seven train-only submissions. The fit reproduces the recorded transfer line exactly.](figures/fig03_local_public_transfer.svg){width=70%}

**Known limits.** B has been reused for selection many times, so it is a research holdout, not a fresh
test; reported intervals condition on the selected models and omit selection uncertainty. A and B come from
the same period. The train holdout uses the P3 proxy rather than the organiser mask. Chain linkage is
inferred and may be incomplete. Neither local cohort measures transfer to the hidden final period.

# 4. The production system

## 4.1 Pipeline

1. **Mask model P3.** Causal GRU (192 units) trained on validation half A to predict `is_scored`.
2. **Loss.** Weighted MSE per target with row weight |y| × (P3 + 0.05).
3. **Teachers (training only).** *Lookahead teachers*: gated dilated causal convolutions (receptive
   field 2,047 rows, 1.36 M parameters) fed inputs shifted L rows into the future (LA8–LA64). *ENS6*: six
   causal students, themselves distilled from lookahead teachers, selected greedily (Caruana) on half A
   from 25 candidates; B 0.68297.
4. **Student.** 112 raw columns plus first differences (224 inputs), standardised; linear projection to
   128 with SiLU; two GRU layers of 128; linear head — **227,202 parameters**. Six epochs on train,
   batch 128, truncated BPTT over 1,000-row chunks, AdamW 2e-3, target = ENS6. B 0.68236.
5. **Validation fine-tune.** Four epochs on all validation sequences, learning rate 3e-4, true mask as
   weights, target = 0.5 × ENS6 + 0.5 × label. The A→B analogue gains +0.0014.
6. **Export.** Weights run in a NumPy/Numba streaming engine with no PyTorch at inference. Float32 parity
   with PyTorch is within 2e-6 over full sequences (5.36e-6 in the 30 October audit). Local throughput is
   16–18 µs/row; the scorer took 24m31s–25m41s.

The submitted model never sees future rows; future information enters only through training targets
(learning using privileged information).

## 4.2 Where the public score came from

![Public score gained by each adopted step, and the gap to first place at the last successful retrieval.](figures/fig02_public_gain_steps.svg)

| Date | Rank | Best public | Note |
|---|---:|---:|---|
| 27 Oct 18:30 UTC | 217 / 5,526 | 0.66004 | first all-valid fine-tune; 1st place then 0.67434 |
| 28 Oct | 88 / 5,534 | 0.66404 | ENS6 student with fine-tune scored |
| 29 Oct 04:51 UTC | 92 / 5,564 | 0.66404 | before seed 2 |
| 29 Oct 06:31 UTC | 81 / 5,565 | 0.66442 | seed 2 scored |
| 29 Oct 11:01 UTC | 84 / 5,574 | 0.66442 | 1st 0.67450, 2nd 0.67444, 3rd 0.67387 |
| 30 Oct 00:31 UTC | 86 / 5,584 | 0.66442 | no qualified upload |
| 31 Oct 01:41 UTC | 87 / 5,613 | 0.66442 | no qualified upload |

The full log of all 23 submissions is in Appendix A. Two GRU128 + LSTM128 pairs scored concurrently with
other submissions timed out at 61m57s, although a comparable pair took 50m26s alone. Since 30 October a
submission must run alone and be projected at ≤55 minutes, and below 60 minutes under a 10% stress factor.

# 5. What worked, and why

## 5.1 Weighting rows by the probability that they are scored

Training rows are weighted by a causal estimate of P(row is scored). This added +0.0013 on B but
+0.00515 publicly (0.64861 → 0.65376) — the largest single public gain. Raising the weight exponent to 2
lost 0.0012 on B and 0.0011 publicly, and cost 0.012 on all rows; the production recipe keeps exponent 1,
which also has the best all-rows score among train-only models. A lookahead or bidirectional mask model
does not improve P3, and the mask is independent of the targets given P3, so label-aware weights add
nothing.

## 5.2 Learning from privileged (future-aware) teachers

A teacher that sees the next 16 rows writes training targets for a causal student. At matched length the
student gains +0.0051 on B over training on labels (0.67511 → 0.68024). The teacher ladder is steep, but
student quality peaks at L = 32 and falls at L = 64 (Figure 4): too informative a teacher produces targets
the causal student cannot reach, the rise-then-fall shape predicted for privileged-feature distillation
(Yang et al., 2022). A label-trained GRU scores +0.0165 better on its own training sequences than on
comparable held-out ones; teacher memorisation is much smaller (+0.003), one reason distilled students
beat label-trained ones.

![Lookahead teachers (left) and the causal students distilled from them (right). Student runs: four epochs, train only, valid B. The six-epoch LA16 student reaches 0.68089.](figures/fig04_lookahead_teachers.svg)

## 5.3 A causal ensemble as the final teacher

Averaging privileged-teacher students produces a teacher a causal student can actually copy. ENS6
(Caruana selection of six from 25 students on half A) improved the student by +0.0015 on B over the LA16
student. Publicly it scored +0.0049 above the previous train-only submission (0.65671 → 0.66162), but that
submission was an LSTM student of the earlier T12 teacher, so the public step also changed architecture
and teacher generation. A GRU128 student
reaches ENS6 almost exactly (final training loss 0.0018). Refreshing ENS6 with two wider members raised the
teacher by +0.0008 but the student by only +0.00007 (three seeds): the GRU128 keeps about 10% of a
capacity-driven teacher gain.

## 5.4 Fine-tuning on the validation period

Validation is a different, denser period than train. Fine-tuning on it gains +0.0014 locally (A→B) and
+0.0024 to +0.0033 publicly. An equal teacher/label target is best: with the LA16 teacher, teacher share
α = 0.5 scores 0.68264 against 0.68174 for labels only and 0.68159 for the teacher only (Figure 10a). Four
epochs at 3e-4 is best, and the fine-tuned weights sit at the B optimum along the base-to-fine-tune line;
extrapolating past them loses on both B and the train holdout (Figure 10b–c). The 30 October technical
report labelled α as the label share; it is the teacher share.

![Validation fine-tune: teacher share of the target, LA16 recipe, mean of three seeds (a); interpolation between base and fine-tuned ENS6 weights, mean of two fine-tune seeds, λ = 1 is production (b, c).](figures/fig10_validation_fine_tune.svg)

## 5.5 More data helps, with diminishing returns

On the early label-trained protocol, 2,500 → 5,000 → ~9,500 training sequences gave B 0.66187 → 0.67241 →
0.67511 at equal optimiser steps (Figure 5). Adding validation half A to train with true-mask weights gave
+0.0008, less than fine-tuning on it.

![Data scaling on the label-trained baseline protocol.](figures/fig05_data_scaling.svg){width=65%}

# 6. What did not work

Figure 6 places 51 controlled comparisons on one axis, chosen to cover every family; the tables that
follow list more. Circles are valid B; diamonds are the P3 train holdout or a fitting-data screen, which
have similar but not identical scales. The shaded band is the seed-to-seed spread. Off-scale values are
printed.

![Fifty-one controlled comparisons, each as the change against its matched control. Only the blue entries were adopted.](figures/fig06_experiment_catalogue.svg)

## 6.1 Teachers and distillation

| Experiment | Result |
|---|---|
| Distil from LA16 instead of labels | **+0.0051** at matched length. Adopted |
| Teacher horizon LA8 / LA16 / LA32 / LA64 | 0.67917 / 0.68024 / 0.68080 / 0.67930 |
| Causal ensemble teacher ENS6 | **+0.0015** over the LA16 student. Adopted |
| Averaged lookahead teachers (LAMIX, LA16ENS) | +0.0001 / +0.0008 |
| Cross-fitted (out-of-fold) teacher | +0.0002 |
| Hidden-feature distillation | +0.00005 |
| Online teacher on density-augmented inputs | −0.0004 |
| Curriculum LA8 → LA16 | +0.0001 |
| Expected-magnitude (moment) teacher | +0.0004 against its own control |
| Refreshed teacher ENS6R | +0.00007 base / −0.00005 after fine-tune, three seeds |
| Half the labels replaced by LA64 targets | +0.00018 (gate +0.0007); worse on holdout |
| Teacher-magnitude / uniform row weights instead of \|y\| | −0.0076 / −0.0018 |
| Teacher adapted on validation before distillation | −0.0006 |
| Second GRU trained on the lookahead teacher's residual | −0.0002 / −0.0003 (LA16 / LA64); residual correlation 0.01–0.05 |

## 6.2 Capacity and architecture

| Experiment | Result |
|---|---|
| LSTM128 vs GRU128 | Equal accuracy; LSTM about 35% slower on the scorer |
| GRU192 / GRU256 on LA16 | +0.0008 / +0.0008 |
| GRU256 on LA16ENS | +0.0016 train-only, **equal after the fine-tune**, 72 µs/row (about 107 scorer minutes) |
| One-layer GRU256 / GRU224 that fit the budget | −0.0003 / −0.0003 after fine-tune |
| Pair of GRU96s on different teachers | −0.0007; members correlate 0.9967 |
| minGRU × 4 with/without long-memory init | +0.0001 / −0.0006 |
| Convolutional book encoder | +0.0008 |
| Separate per-instrument memories | +0.0002; class 3 worse |
| Local attention over the last 128 recurrent states | −0.0004 against a current-state control (P3 holdout) |
| 7.0 M-parameter hybrid of 2025–26 LLM blocks (Gated DeltaNet, sliding attention, SwiGLU) | B 0.68217 vs GRU256 0.68328; fits the teacher better, generalises worse |
| Error-feedback fast-weight memory | −0.0109 / −0.0053 in two cohorts |
| Learned input normalisation / whitening / bilinear input | +0.0004 / −0.0002 / 0.0000 |
| Learned-boundary LayerNorm | +0.00039 / +0.00045 (gate +0.0005) |

## 6.3 Objectives and optimisation

| Experiment | Result |
|---|---|
| Row-weight exponent γ = 2 / γ = 0.5 | −0.0012 / −0.0016; γ = 2 also −0.0011 public |
| 64-bin histogram auxiliary head | +0.0011 on the LA16 recipe; +0.0006 against the ENS6 three-seed mean, −0.0005 holdout |
| Pure histogram (distributional) loss | −0.0023 |
| Exact joint-lattice head | −0.0003; class 3 worse, −0.0012 on holdout |
| MSE + weighted-Pearson fine-tune loss | +0.0001 |
| Next-event auxiliary heads | −0.0001 to −0.0007 |
| Future-input auxiliary head (weights 0.003 / 0.03) | −0.0005 / −0.0010 |
| Muon optimiser (three learning rates) | −0.0002 at the holdout-chosen rate |

## 6.4 Inputs and features

| Experiment | Result |
|---|---|
| Event flags, time since change, change-rate EMAs | −0.0005 |
| Cross-sectional block statistics (label model) | +0.0016, not reproduced on distilled students |
| Ordinal order-flow-like features | +0.0006 |
| Exact discrete book-state memory (36 features, residual head) | −0.0001 |
| Event-anchored i1 and trade changes since the last i0 event | −0.0003 |
| First-99-row prefix summaries / signed cross-instrument area | −0.0006 / −0.0011 on screening cohorts |
| Staged self-supervised input pretraining | −0.0011 / −0.0025 against two controls |
| Whole-sequence summaries (non-causal diagnostic) | no gain (0.68060) |

## 6.5 Training procedure

| Experiment | Result |
|---|---|
| Epoch count | 3–4 best on labels, 6 with distillation |
| Longer chunks / state replay / longer backward reach | 0.0000 / −0.0001 / fails |
| Interleaved chunk order | +0.0012 on seed 0; −0.00004 in three-seed confirmation |
| Dropout, weight decay, weight EMA, input jitter | 0.0000 |
| Event-density augmentation / same-class mixup | +0.0001 to +0.0008 / −0.0008 |
| Hard-example fine-tune (soft weights / hardest quarter) | −0.0025 / −0.0072 |
| Train-label stage before the fine-tune | +0.0003 B; public 0.66405 (no change) |

## 6.6 Adaptation, readouts and ensembles

| Experiment | Result |
|---|---|
| Fine-tune on validation half A | **+0.0014 B; +0.0024 to +0.0033 public**. Adopted |
| Ridge readout on current-row products | +0.0015 local, **−0.00005 public** |
| Tree readout / frozen-layer probes | 0.0000 / ≤ +0.0006 with intervals crossing 0 |
| Weight interpolation or extrapolation along the fine-tune | best at the fine-tuned weights |
| AdaBN, per-sequence scaling, prediction smoothing, level de-shrinkage | all worse |
| Tick-class specialists, causally routed | +0.0006; class 3 unchanged |
| Input-only hard-specialist gate | +0.0002 B [−0.0001, +0.0005]; −0.0007 holdout |
| Three-seed average of one recipe | +0.0002 vs the mean single; −0.0001 vs the best single |
| Full-budget ENS6 + LA16 pair (47 min projected) | +0.0004 B but −0.0003 train holdout: fails |
| Delayed true labels (oracle, 16-row delay) | +0.131, but labels never arrive at inference |
| Delayed labels reconstructed from LA64 / LA256 | −0.003 / −0.011 |

# 7. Where the remaining error is

## 7.1 Capacity is not the bottleneck

Students of the same teacher correlate 0.995–0.999. Width helped only on lookahead targets the causal
model cannot reach, and that help disappeared after the fine-tune. A 7 M-parameter hybrid fits its teacher
better than a GRU256 and generalises worse. Inside the production student, the representation is
low-dimensional (participation ratio 10.0 in layer 0 and 7.0 in layer 1 of 128 units); the strongest units
encode i0 book size, time since the last i0 event and event rate; no single unit carries the teachers'
extra knowledge, and no unit ablation costs more than 0.0015 B.

## 7.2 One tick class and one kind of row

![Metric weight and residual error by tick class (a), and within-class correlation (b), for the reproduced normal control on B.](figures/fig07_error_by_tick_class.svg)

Class 3 carries 48.88% of the metric weight and 67.90% of the affine residual error, and scores 0.430
within class. Quiet class-3 rows alone hold 36% of the weight and 54% of the consensus error. Rows 16–1,023
after the last i0 event hold 45% of the weight and 62% of the error; rows at an i0 event hold 21% of the
weight and 11% of the error. Every causal model we trained — GRU128, GRU256, the 7 M hybrid, the ENS6
teacher — has the same class profile, with 21% of class-3 tail weight on the wrong sign.

Comparing the causal ensemble with lookahead teachers on target 0, 88% (LA16) and 86% (LA64) of the gap
lies on rows with no i0 mid-price change and no trade (a stricter "quiet" than above), and the difference
direction t0 − t1 carries 94–98% of the teacher advantage. Replacing each
sequence's mean prediction with the realised mean adds +0.030 to +0.036.

## 7.3 The models fail together

![Mean member, equal-weight average and best member for four pools of cached students on B.](figures/fig09_ensemble_limits.svg)

For one target the equal-weight average scores exactly *Q* × *D*: scale-weighted mean member quality times
a diversity factor. Our 166 train-only members correlate 0.983 on average, so *D* = 1.0084 and averaging
recovers under 1% of the score. After A-calibration, the consensus's own error is 98.6% of the mean
member's error. Of B's metric weight, 79.5% sits on rows where at least 95% of members have the correct
sign and 11.6% on rows where at most 5% do. The best honest ensemble selection gains +0.001 to +0.002 over
the best single model; even choosing on B itself reaches 0.68613. A useful ensemble partner would need a
weighted prediction correlation of at most 0.982 at equal quality for +0.003; ours are 0.995–0.999.

## 7.4 Value of information

![Gain over the calibrated causal consensus when one future fact is added (per-class least squares fitted on A, scored on B). Blue: facts about what the next i0 event will be.](figures/fig08_value_of_information.svg)

Knowing the 22-column i0 book change at the next i0 event lifts the calibrated consensus from 0.682 to
0.840, and alone scores 0.737 — above every causal model. Knowing *when* the next events occur adds only
0.002; a fixed 16-row window adds 0.002 because the heavy rows sit in long quiet stretches. These are
oracles, not models: they measure what is missing, not how much of it a causal model could predict.

# 8. Latest research round, 30–31 October

A missing-work audit concluded that the gap was evidence, not ideas: no experiment had directly measured
whether causal inputs carry information about the next event beyond the current recurrent state, and no
evaluation had isolated the full teacher/student/calibration pipeline in whole-chain folds.

## 8.1 Frozen-state next-event probe (failed)

A frozen production GRU (`gru128_ens6_e6`) was advanced causally; its 258-column state *S* and a fixed
365-column dictionary of raw causal features *F* were used to predict the direction and signed size of the
next i0 jump on a statistical energy axis. One shared 64-unit network per arm, three whole-chain inner
folds, 822 chain-purged A sequences; evaluated on B (902 chains) and the train holdout (198 chains).
Primary population: quiet class-3 rows (4.59 M on B, 1.32 M on holdout).

| Endpoint | B gain of S + F over S | Holdout gain |
|---|---|---|
| Direction log loss | −0.00557 [−0.00763, −0.00350] | −0.01237 [−0.02080, −0.00389] |
| Signed size MSE | −0.00100 [−0.00291, +0.00081] | +0.00642 [−0.00202, +0.01596] |

Direction worsened and size was inconclusive. F alone predicted size better than S, so the failure
indicated a problem with the joint readout as much as with the information.

## 8.2 Residual readouts and target-aligned projections (one endpoint passed)

The redesign keeps a state-only predictor frozen and learns a zero-initialised correction from S + F, with
matched state-only and within-sequence-shuffled-F corrections, cross-fitted nuisance offsets, a separate
projection pool of 166 sequences and shrinkage chosen from {0, 0.25, 0.5, 1} in three whole-chain folds.
Four endpoints; Bonferroni over four endpoints × two cohorts.

| Endpoint | B loss reduction [99.375% interval] | Holdout | Advances |
|---|---|---|---|
| Energy-axis direction | −0.00233 [−0.00324, −0.00149] | −0.00211 [−0.00493, +0.00072] | No |
| **Signed energy-axis size** | **+0.00135 [+0.00072, +0.00199]** | **+0.00463 [+0.00158, +0.00818]** | **Yes** |
| Target-aligned projection t0 | −0.00279 [−0.00446, −0.00114] | −0.00519 [−0.01092, +0.00014] | No |
| Target-aligned projection t1 | −0.00377 [−0.00559, −0.00199] | −0.00598 [−0.01203, −0.00033] | No |

State-only and shuffled corrections chose shrinkage 0; the feature correction chose 0.25 for all four.
Signed-size MSE fell from 0.22768 to 0.22633 on B and from 0.26709 to 0.26246 on holdout, and the all-row
guards passed. **For this learner, on these research-exposed cohorts, it is the first verified evidence
that raw causal features add next-event information beyond the frozen recurrent state.** It does not
establish conditional independence or an information bound. An independent verifier, sharing no statistics
code with the experiment, reproduced every interval and the decision.

## 8.3 From event size to the competition metric (failed)

The passed size correction was turned into out-of-fold features (state-only forecast *m*, scaled
correction *d*, shuffled-feature correction *d*~perm~) and fed to a fixed weighted ridge residual
calibration of each target, against an unchanged backbone, a state-only calibration and a placebo.

| Predictor | B, true mask | Holdout, P3 proxy |
|---|---:|---:|
| Unchanged backbone | **0.68236** | **0.67659** |
| State-only calibration | 0.67580 | 0.66883 |
| Event-feature candidate | 0.67569 | 0.66883 |
| Shuffled-feature calibration | 0.67579 | 0.66876 |

![Latest round: the event-size gain (a) does not carry over to the target metric, against the state-only calibration (b) or the unchanged backbone (c).](figures/fig12_latest_round.svg)

The candidate lost 0.00011 to the state-only calibration on B (interval entirely below zero) and was
indistinguishable from it on holdout; the calibration itself cost 0.0066–0.0078 against the backbone. All
twelve cross-fitted event heads exactly reproduced the previous experiment's weights, so the failure is not
an implementation drift. The recipe is closed under its stop rule. What it does **not** show is that the
event-size signal is useless in every model; it shows that this fixed linear readout of it is.

## 8.4 Pipeline isolation

A synthetic preflight now enforces whole-chain 2 × 2 outer/inner partitions, explicit fitting roles,
immutable recipe and ancestry hashes, fold-local statistics, fixed final checkpoints, locked outer-label
access and pooled six-moment scoring; it passes with 30 expected access rejections. It is declared-lineage
infrastructure, not a sandbox, and the real trainers are not yet wired into a nested run.

# 9. Engineering and verification

**Compute.** One RTX 5090 laptop GPU (24 GB), shared with other jobs, through a file-backed queue of
systemd user workers; heavy jobs go through a shared test lock. A six-epoch GRU128 run takes 10–25 minutes;
the 7 M hybrid ran without a CPU limit.

**Tests.** The suite grew from 185 tests at the earliest recorded full run to 1,489 by the end of
29 October, 1,696 during 30 October and 1,765 in the latest full run. It covers causal prefix and chunk invariance,
export parity, metric correctness, partition and chain isolation, bootstrap statistics and every
experimental model path.

**Inference budget.** The production GRU uses about 40% of the scorer budget (Figure 11). Wider
single-layer models and pairs fit; two-layer GRU256 does not. The int8/bf16 engine paths compress storage
only and still multiply in float32.

![Measured and projected scorer time per architecture. Grey: over budget.](figures/fig11_cpu_budget.svg)

**Submission operations.** Uploads go through the T3 browser at the organiser's site. Three scheduled checks
(00:05, 00:50, 01:40 UTC) record scores and submit only zips the current plan marks as parity-passed and
qualified; since 30 October the queue has been empty because nothing qualified. The scheduled checks still
apply the earlier ~40-minute alone-time limit, whereas the research policy allows up to 55 minutes; a
candidate projected between 40 and 55 minutes would need a manual upload decision.

# 10. Discussion

**What we know with reasonable confidence.**
Within the families we tested, capacity, optimiser, loss shape and ensembling do not move the score. Our
leading hypothesis — an association, not an established causal ceiling — is that the limit is causal
information about the next i0 event. Our tested model family converges to one function given one teacher. Privileged
teachers help only while their targets remain reachable. Validation-period adaptation transfers to the
public test better than local scores suggest; readout heads do not transfer at all.

**What we do not know.**
How much of the next event is predictable at all from the past: the oracles bound what is missing, not what
is recoverable. Whether a nonlinear, end-to-end use of the event-size signal inside the recurrent model
would help, given that the linear readout did not. How the hidden final period differs from validation.
How far public leaderboard order survives private re-scoring; the Predictorium competition saw one entry
move from public fifth to private twelfth.

**Threats to validity.**
B has been reused heavily; train-holdout screening cohorts are also research-exposed. Small effects
(< 0.001) are below seed noise and should not be ranked. The local-to-public fit uses seven points. P3 is a
proxy for the hidden mask. Chain linkage is inferred. All conclusions are conditional on the model
families, features and budgets actually tested.

# 11. Open questions and options

These are options with their evidence, not decisions.

| Option | Evidence for | Evidence against / cost | Deadline |
|---|---|---|---|
| Team merge with a genuinely different model | Only route with a modelled +0.003 to +0.010 upside at equal quality | +0.003 needs weighted prediction correlation ≤ 0.982, +0.010 needs ≤ 0.941; ours correlate 0.995–0.999 with each other; cannot be measured before an irreversible join; we chose to continue solo | **1 Nov 23:59 UTC** |
| End-to-end use of the event-size signal (e.g. F features or event-size supervision inside the student) | Verified causal size information beyond the state (8.2) | Event auxiliaries, engineered features and the linear readout all failed; low prior odds | before 10 Nov |
| Fold-isolated full-pipeline evaluation (Gap 2) | Gives a trustworthy baseline for final selection | GPU-hours; does not by itself raise the score | before final selection |
| Robust final selection | Shake-up precedent; hidden mask may differ | Protects rank, adds no signal | freeze new hypotheses 10 Nov; final 15 Nov |
| Questions for an external reviewer | Section 8 of `TECHNICAL_REPORT.md` lists seven | — | any time |

**Calendar.** Team merge closes 1 November 23:59 UTC. New hypotheses stop on 10 November. Final
submissions close 15 November; the three scheduled submission checks must be deleted after that date.

# Appendix A. Public submission log

| Date (UTC) | Submission | All-valid | B | Public | Scoring time |
|---|---|---:|---:|---:|---|
| 25 Oct | gru128_diff | 0.67936 | 0.67198 | 0.64861 | 25m46s |
| 25 Oct | baseline_submission (organisers) | 0.61705 | | 0.59353 | 25m41s |
| 25 Oct | zero (timing probe) | | | 0.00000 | 2m52s |
| 25 Oct | gru128_rw1 | 0.68083 | 0.67330 | 0.65376 | 25m52s |
| 25 Oct | ens gru128_rw1 + lstm128 (0.5/0.5) | 0.68376 | | 0.65578 | 50m26s |
| 26 Oct | lstm128_kd10 (student of T5) | 0.68510 | 0.67791 | 0.65578 | 34m57s |
| 26 Oct | gru128_rw2 (γ = 2) | 0.68070 | 0.67374 | 0.65268 | 25m41s |
| 26 Oct | ens_gruP3_lstmPf (pair, train only) | 0.68503 | 0.67814 | timeout | 61m57s |
| 26 Oct | ens_fin_rw1 (pair, train + valid) | | | timeout | 61m57s |
| 26 Oct | lstm128_kd12fin (T12 student, train + valid) | | 0.67841\* | 0.65659 | 34m22s |
| 27 Oct | lstm128_kd12 (T12 student, train only) | 0.68526 | 0.67771 | 0.65671 | 35m32s |
| 27 Oct | lstm128_kd12_ftall | 0.69677\* | 0.69029\* | 0.66004 | 35m32s |
| 27 Oct | gru128_kd12fin_y_ft | 0.71178\* | 0.70603\* | 0.65858 | 24m22s |
| 27 Oct | gru128_kd12fin_y_s1_ft | | | 0.65972 | 24m11s |
| 27 Oct | lstm128_kd12fin_y_ft | | | 0.65826 | 33m51s |
| 28 Oct | lstm128_kd12_ftall_ro (+ readout) | | (A 0.68064) | 0.65999 | 37m51s |
| 28 Oct | lstm128_kd12_ftall_e8_ro | | (A 0.68076) | 0.66001 | 37m36s |
| 28 Oct | gru128_ens6e6 (ENS6 student, train only) | 0.68938 | 0.68236 | 0.66162 | 24m31s |
| 28 Oct | gru128_ens6_ftall | | (A 0.68376) | 0.66404 | 24m51s |
| 28 Oct | gru128_ens6_ftall_s1 | | | 0.66403 | 25m16s |
| 29 Oct | **gru128_ens6_ftall_s2** | | | **0.66442** | 25m41s |
| 29 Oct | gru128_ens6_trlab_ftall | | | 0.66405 | 25m41s |
| 29 Oct | gru128_la16e6_ftall | | (A 0.68262) | 0.66382 | 24m32s |

\* In-sample (the model was trained on these validation rows). "A" = the matching model fitted on half A
only, scored on B.

# Appendix B. Experiment index

| Date | Protocol | Question | Outcome |
|---|---|---|---|
| 27 Oct | `RESEARCH.md` | Deep-research synthesis; privileged teachers; representation/objective rounds | LA16/ENS6 adopted; capacity, histogram, minGRU, OFI, moment teacher not promoted |
| 29 Oct | `RESEARCH_20261029.md` | Input conditioning: whitening, bilinear input | No gain |
| 29 Oct | `RESEARCH_20261029_STATE.md` | Recurrent-state replay | Failed masked-validation gates |
| 29 Oct | `RESEARCH_20261029_GRADIENT.md` | Does gradient reach across chunk boundaries matter? | 3 of 6 windows qualify (4 needed): not advanced |
| 29 Oct | `RESEARCH_20261029_NORMALIZER.md` | Does per-chunk loss normalisation distort gradients? | Below both thresholds: not advanced |
| 29 Oct | `RESEARCH_20261029_PUBLIC_FOLLOWUP.md` | Seed and train-label public probes; prefix, area screens | Seed 2 best public; others closed |
| 29 Oct | `RESEARCH_20261029_RETENTION.md` | Does the student retain ENS6R's increment? | Continuation gate failed |
| 29 Oct | `RESEARCH_20261029_LABEL_HALF*.md` | Replace half the labels with LA64 targets | +0.00018, gate +0.0007: failed |
| 29 Oct | `RESEARCH_20261029_EVENT_DIAGNOSTIC*.md` | Do longer-lookahead students overreach on dense rows? | Contrast passes, benefit fails: gate failed |
| 29 Oct | `RESEARCH_20261029_AREA*.md` | Cross-instrument signed area | Both cohorts lose: failed |
| 29 Oct | `RESEARCH_20261029_FAST_MEMORY*.md` | Learned error-feedback memory | −0.011 / −0.005: failed |
| 29 Oct | `RESEARCH_20261029_INPUT_PRETRAINING*.md` | Staged future-input pretraining | −0.0011 / −0.0025: failed |
| 29 Oct | `RESEARCH_20261029_CHUNK_ORDER*.md` | Interleaved chunk order | Seed 0 passed; three-seed confirmation failed |
| 29 Oct | `RESEARCH_20261029_BOUNDARY_NORM*.md` | Learned-boundary normalisation | +0.0004, gate +0.0005: failed |
| 29 Oct | `RESEARCH_20261029_PRETRAINING_AUGMENTATION.md` | Pretraining and augmentation audit; mixup | Mixup −0.0008: failed |
| 29 Oct | `RESEARCH_20261029_FIRST.md` | First-place investigation | No measured route |
| 30 Oct | `RESEARCH_20261030_RESIDUAL.md` | Can a causal GRU predict the teacher's advantage? | Residual correlation 0.01–0.05: closed |
| 30 Oct | `RESEARCH_20261030_HYBRID.md` | Does a 7 M LLM-style hybrid raise the ceiling? | Worse than GRU256: closed |
| 30 Oct | `RESEARCH_20261030_MUON.md` | Muon optimiser | −0.0002: closed |
| 30 Oct | `RESEARCH_20261030_INPUT_AUX.md` | Joint future-input auxiliary head | −0.0005 / −0.0010: closed |
| 30 Oct | `RESEARCH_20261030_HARD_EXAMPLES.md` | Hard-example fine-tuning | −0.0025: closed |
| 30 Oct | `RESEARCH_20261030_BEHAVIOUR.md` | Ensemble algebra, shared errors, value of information, neuron atlas | Diagnostic (Section 7) |
| 30 Oct | `RESEARCH_20261030_CPU_BUDGET*.md` | Full-budget pair | Runtime passes, accuracy fails |
| 30 Oct | `RESEARCH_20261030_LOCAL_ATTENTION*.md` | Joint recurrent attention | −0.0004: failed |
| 30 Oct | `RESEARCH_20261030_SCORE_GAP*.md` | Why ~0.68; causal specialist gate | Audit passes; gate +0.0002: failed |
| 30 Oct | `RESEARCH_20261030_PRIOR_COMPETITIONS.md` | Evidence from completed Wunder competitions | No transferable recipe |
| 30 Oct | `RESEARCH_20261030_MISSING_WORK.md` | What evidence is missing? | Defined Gaps 1–3 |
| 30 Oct | `RESEARCH_20261030_NEXT_EVENT*.md` | Frozen-state next-event probe | Failed |
| 31 Oct | `RESEARCH_20261031_RESIDUAL_EVENT*.md` | Residual readouts, target-aligned projections | Signed size passed |
| 31 Oct | `RESEARCH_20261031_EVENT_TARGET*.md` | Event size → competition metric | Failed |

Earlier experiments (25–28 October), recorded in `NOTES.md`, are summarised in Section 6.

# Appendix C. Reproducibility

| Item | Location |
|---|---|
| Chronological log and submission table | `NOTES.md` |
| Protocols and results | `RESEARCH_*.md` (Appendix B) |
| Bottleneck route map | `DIAGNOSIS.md` |
| Model and training loop | `connectome/model.py`, `connectome/train.py` |
| CPU engine and exporter | `connectome/engine.py`, `connectome/export.py` |
| Lookahead teachers, ensemble targets | `scripts/tcn_teacher.py`, `scripts/teacher_preds.py` |
| Scoring-mask model | `scripts/mask_model.py` |
| Production packaging | `tools/ship.sh` (train-only base → fine-tune → export → parity → package) |
| Latest-round runners and verifiers | `scripts/residual_event_probe.py`, `scripts/verify_residual_event.py`, `scripts/event_target_probe.py`, `scripts/verify_event_target.py` |
| Run evidence | `runs/<name>/meta.json`, logs, checkpoints, receipts |
| Best submission | `gru128_ens6_ftall_s2` (base `gru128_ens6_e6_s2`) |

This report is rebuilt with `./build.sh` in its directory: `make_figures.py` (any Python with matplotlib)
writes `figures/`, pandoc renders `REPORT.html` and headless Chromium prints `REPORT.pdf`.

# Appendix D. Glossary

| Term | Meaning |
|---|---|
| A, B | Validation halves; fit on A, score on B |
| P3 | Causal model of P(row is scored); also the soft mask for the train holdout |
| LA*L* | Teacher that sees *L* future rows (training only) |
| ENS6 | Six-member causal ensemble teacher, Caruana-selected on A |
| T12 | Earlier twelve-model causal ensemble teacher |
| ftall | Fine-tuned on all validation sequences |
| Class 0–3 | Tick-size classes, q = 0.125 / 0.241 / 0.469 / 0.657 |
| Quiet row | No i0 price-block change on that row (Section 7.2 also uses a stricter version: no i0 mid change and no trade) |
| Chain | Group of sequences cut from one longer recording |
| WP | Mean of the two weighted Pearson correlations |
| *S*, *F* | Frozen recurrent state (258 columns); raw causal feature dictionary (365 columns) |

# Appendix E. References

Privileged information and distillation

- Yang et al. (2022), privileged-feature distillation: <https://arxiv.org/abs/2209.08754>
- TRAM, learning using privileged information: <https://arxiv.org/abs/2202.09244>
- Privileged-information study: <https://arxiv.org/abs/2303.01806>
- Streaming ASR with a non-streaming teacher: <https://arxiv.org/abs/2308.16415>
- Privileged knowledge distillation for online action detection: <https://arxiv.org/abs/2011.09158>
- Beyer et al. (2022), consistent teaching: <https://arxiv.org/abs/2106.05237>
- Takamoto et al., regression knowledge distillation: <https://arxiv.org/html/2002.12597>

Architectures, losses and adaptation

- Were RNNs All We Needed? (minGRU): <https://arxiv.org/html/2410.01201v3>
- HL-Gauss: <https://arxiv.org/abs/2403.03950>
- DAIN: <https://arxiv.org/abs/1902.07892>
- LOBCAST benchmark: <https://arxiv.org/abs/2308.01915>
- Temporal Routing Adaptor: <https://arxiv.org/abs/2106.12950>
- SAF test-time adaptation: <https://arxiv.org/abs/2202.02403>
- Cont, Kukanov and Stoikov, order-flow imbalance: <https://arxiv.org/html/1011.6402v3>

Completed competitions

- Wunder 2025 official finals: <https://wundernn.io/wunder_challenge/finals>
- Jane Street 2024 eighth-place write-up: <https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md>
- Predictorium public solution: <https://github.com/londrwus/solution_wunderfund>
