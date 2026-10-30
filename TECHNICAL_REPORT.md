---
title: "Wunder Fund Alpha Connectome: technical report"
subtitle: "Methods, results and open questions, as of 30 October 2026"
author: "Abhyudaya Baiju Tharakan (team alikestocodes)"
date: "30 October 2026"
---

> **Confidential until 15 November 2026.** The competition rules forbid sharing code, models or
> detailed strategies publicly, or privately with other participants, before the competition ends.
> This report is for discussion with a reviewer who is not a participant. Do not post or forward it.

# 1. Summary

The task is to forecast two anonymised indicators of the future price of an instrument from a stream of
limit-order-book features, one row at a time, on a single CPU core. Scoring is a global weighted Pearson
correlation over a hidden subset of rows.

Our best public score is **0.66442** (rank 86 of 5,584 on 30 October). The organisers' baseline scores
0.59353; first place is **0.67450**, third **0.67387**. The gap to first is **0.0101**.

The model behind the best score is a two-layer GRU with 128 units (227,202 parameters). It is trained by
distillation from an ensemble of teachers, some of which were trained with access to future rows, then
fine-tuned on the validation set. Four steps produced almost all of the gain over a plain GRU:

| Submission | Public score | Change |
|----------------------------------------------|---------:|------------:|
| Plain GRU128 on raw inputs and their differences | 0.64861 | |
| + weight training rows by a learned P(row is scored) | 0.65376 | +0.0052 |
| LSTM student of a causal ensemble teacher, train data only | 0.65671 | +0.0030 |
| GRU student of ENS6 (ensemble of future-aware students), train data only | 0.66162 | +0.0049 |
| + fine-tune on all validation sequences | 0.66404 | +0.0024 |
| Same recipe, best of three seeds | **0.66442** | +0.0004 (seed noise) |

Since 28 October, dozens of further pre-registered experiments have each moved the local score by at most
about 0.0015, and none survived confirmation. Seed noise is about 0.0004 to 0.0007. Section 5 lists them. Section 6 shows where the remaining
error sits: almost all of it is on "quiet" rows, where the model must anticipate the next price move of the
instrument before any input changes, and half of the metric weight falls on one hard sequence class where
the model's correlation is only 0.43.

Section 8 lists the questions we would most like a second opinion on.

# 2. The problem

## 2.1 Data

| Split | Sequences | Rows | Labels | Scoring mask |
|---|---:|---:|---|---|
| Train | 10,607 | 212 million | yes | no |
| Validation | 1,873 | 37.5 million | yes | yes (`is_scored`) |
| Test (hidden, run by the platform) | 1,970 | 39.4 million | hidden | hidden |

Each sequence has 20,000 rows. Each row has 112 float32 features:

- **i0** and **i1**, two instruments, each with 22 price-like and 22 volume-like book columns (11 bid, 11 ask)
  plus 4 trade-price and 4 trade-volume columns: 52 per instrument.
- **a0 to a7**, eight unexplained extra columns.

Targets **t0** and **t1** are two undisclosed "indicators of the future price movement" of i0. There are no
targets for i1.

## 2.2 Metric

For each target separately, on rows where `is_scored` is true:

$$y_i = \mathrm{clip}(t_i,-2,2),\quad \hat y_i = \mathrm{clip}(p_i,-2,2),\quad w_i = |y_i|,$$

$$\rho_w = \frac{\sum_i w_i (y_i-\bar y_w)(\hat y_i-\bar{\hat y}_w)}{\sqrt{\sum_i w_i (y_i-\bar y_w)^2 \sum_i w_i(\hat y_i-\bar{\hat y}_w)^2}}.$$

The score is the mean of the two correlations. Moments are pooled across all sequences, not averaged per
sequence. Our implementation reproduces the organisers' baseline score (0.617052) exactly.

Two consequences shaped the work. The weight is the absolute *target*, so large moves dominate; and the
scoring mask is hidden at test time, so the model must predict every row as if it counted.

## 2.3 Constraints

- **Causal and stateful.** The platform calls `predict()` once per row, in order. A prediction may use only
  the current and earlier rows of the same sequence. State must be reset between sequences, and sequences
  must not be joined or ordered (`seq_ix` is shuffled). The first 99 rows are warm-up and are not scored.
- **The model never sees the mask.** Each call receives only `seq_ix`, `step_in_seq`, `need_prediction`
  (the warm-up flag) and the 112 features.
- **Compute.** One vCPU (AMD EPYC 9224), 60 minutes for all 39.4 million rows, including about 2m52s of
  platform overhead: roughly 87 µs per row on the scorer. Archive at most 20 MB.
- **Data.** Only the supplied train and validation files; no external market data.
- **Submissions.** Five per day. The final ranking uses a separate hidden private dataset.

# 3. What the data looks like

These findings came from direct measurement and constrain everything that follows.

1. **Targets change only on i0 price events.** P(target changes | no i0 price change) is exactly 0; i0 prices
   change on about 29% of rows. Yet holding the forecast constant between i0 events destroys the score
   (0.678 → 0.589): information that arrives between events, mostly from i1, moves the forecast.
2. **i1 carries lead information.** Dropping i1 costs 0.011; dropping a0 to a7 costs 0.0009.
3. **The columns are anonymised mixtures, not ordered book levels.** Within an 11-column price block, all
   columns change on the same rows and the number of distinct row vectors equals the number of distinct
   values in any one column. Columns predict each other with R² 0.977 to 0.9995 and correlate from −0.99 to
   +0.99. This is consistent with a fixed linear mixture of level prices, which a linear input layer can
   already undo; the exact transform is unknown. Index 0 is not necessarily the best bid.
4. **Four tick-size classes.** Within a sequence, both targets lie on a lattice with step
   q ∈ {0.125, 0.241, 0.469, 0.657}. A small classifier recovers the class from the 99 warm-up rows with
   99.8% accuracy. The coarsest class (q = 0.657) holds 48% of the metric weight and is by far the hardest
   (model correlation 0.43 versus 0.74 to 0.80 for the others). t0 and t1 correlate −0.62 to −0.90 by class.
5. **Smooth targets with short runs.** Autocorrelation 0.97 at lag 1, 0.58 at lag 64, 0.05 at lag 1,024.
   The median per-sequence half-life is 83 rows.
6. **Period shift.** A classifier separates train from validation sequences with AUC 0.979, mainly through
   event density (i0 price-change rate 0.19 in train versus 0.29 in validation). No recording continues
   across the train/validation boundary.
7. **Sequences are partly consecutive cuts of longer recordings.** About 17% to 30% link to another
   sequence; linked groups ("chains") are used to make bootstrap intervals honest.
8. **The scoring mask.** About 10% of rows are scored (1% to 39% per sequence), in short bursts tied to
   trade activity and a2/a3. A causal GRU predicts it with AUC 0.947 (model "P3"). Future inputs add
   nothing over P3, and the mask is independent of the target values given P3.
9. **Future inputs are extremely informative.** A convolutional model allowed to see L rows ahead scores
   0.715 (L = 8), 0.743 (16), 0.781 (32), 0.832 (64), 0.935 (256) and 0.990 (±512, centred), against 0.674
   for the same architecture with no future rows. The targets are close to a deterministic function of the
   next few hundred rows.

# 4. Methods

## 4.1 Evaluation protocol

- **Validation halves A and B** (936 / 937 sequences). Anything fitted on validation data (mask model,
  readouts, blend weights, fine-tunes) uses A only; B is scored once. B has been reused for selection many
  times, so it is a research holdout, not a fresh test.
- **Train holdout**: 400 training sequences never used for fitting, scored with P3 as a soft mask. It
  measures robustness to the train period.
- **Chain-grouped bootstrap** for intervals on paired differences.
- **Pre-registration.** Since 27 October, every experiment's arms, controls, budget and pass/fail gate
  were committed to the repository before any result was seen. Typical gates: +0.002 B to promote a
  train-only model; +0.0015 paired mean over three matched seeds to replace the production recipe;
  train-holdout loss no worse than 0.0005.
- **Local-to-public transfer.** Across seven train-only submissions, public ≈ 1.10 × all-validation −
  0.0968 (r = 0.957). Local gains from fine-tuning transferred at 1.7 to 2.4 times; readout heads at about 0.

## 4.2 Production pipeline

1. **Mask model (P3).** Causal GRU (192 units) trained on validation half A to predict `is_scored`.
   Its predictions for train rows weight the training loss.
2. **Loss.** Weighted MSE per target with row weight |y| × (P3 + 0.05). The |y| factor matches the
   metric; the P3 factor focuses training on rows like those scored.
3. **Teachers.**
   - *Lookahead teachers*: gated dilated causal convolution (receptive field 2,047 rows, 1.36 M
     parameters) fed inputs shifted L rows into the future (LA8 to LA64). Training only; never submitted.
   - *ENS6*: an ensemble of six causal students, chosen greedily (Caruana selection) on half A from 25
     candidates. Its members were themselves distilled from lookahead teachers. B 0.68297.
4. **Student.** Features are the 112 raw columns and their first differences (224 inputs), standardised,
   then a linear projection to 128 with SiLU, two GRU layers of 128, and a linear head. Six epochs on the
   train split, batch 128, truncated BPTT over 1,000-row chunks, AdamW at 2e-3, target = ENS6 prediction.
   B 0.68236.
5. **Validation fine-tune.** Four epochs on all validation sequences, learning rate 3e-4, true mask as
   weights, target = 0.5 × ENS6 + 0.5 × label. The A→B analogue gains +0.0014 B.
6. **Export.** Weights go into a small NumPy/Numba streaming engine (no PyTorch at inference). Float32
   parity against PyTorch is within 2e-6 over full sequences. Local throughput is 16 to 18 µs/row; the
   scorer took 24m31s to 25m41s.

The submitted model never sees future rows. Future information enters only through training targets
(learning with privileged information).

## 4.3 Infrastructure

Training runs on one RTX 5090 laptop GPU shared with other jobs, through a file-backed job queue. A
six-epoch GRU128 run takes 10 to 25 minutes. The test suite has about 1,500 tests covering causality
(prefix and chunk invariance), export parity, metric correctness and each experimental model path.

# 5. Everything else we tried

Changes are on valid B, against the matched control of the same experiment, unless stated. Experiments
run after 29 October were screened on a 200-sequence P3-weighted train holdout instead of B, to stop
reusing B; their changes are on that scale. Every row was pre-registered, and none passed its gate
unless marked "Adopted".

## 5.1 Teachers and distillation

| Experiment | Result |
|---|---|
| Distil from lookahead TCN (LA16) instead of labels | **+0.0051** at matched length (0.67511 → 0.68024). Adopted |
| Teacher horizon LA8 / LA16 / LA32 / LA64 | 0.6792 / 0.6802 / 0.6808 / 0.6793: better teachers do not give better students |
| Causal ensemble teacher ENS6 | **+0.0015** over LA16 student. Adopted |
| Mixed / averaged lookahead teachers (LAMIX, LA16ENS) | +0.0001 / +0.0008 |
| Cross-fitted (out-of-fold) teacher | +0.0002. Teacher memorisation is small (+0.003) |
| Feature distillation from teacher's hidden layer | +0.00005 |
| Online teacher on density-augmented inputs | −0.0004 |
| Curriculum LA8 → LA16 | +0.0001 |
| Moment-aware teacher (predicts E[\|y\|] for weights) | +0.0004 vs its control |
| Refreshed teacher ENS6R (+2 GRU256 members; teacher +0.0008) | Student +0.00007 / −0.00005 after fine-tune, three seeds |
| Replace half the labels with LA64 targets | +0.00018 (gate +0.0007); worse on holdout |
| Teacher magnitude or uniform weights instead of \|y\| | −0.0076 / −0.0018 |
| Teacher adapted on validation before distillation | −0.0006 |

## 5.2 Capacity and architecture

| Experiment | Result |
|---|---|
| LSTM128 vs GRU128 | Equal; LSTM is about 35% slower on the scorer |
| GRU192 / GRU256 on LA16 | +0.0008 / +0.0008 |
| GRU256 on LA16ENS | +0.0016 train-only, but **equal after the fine-tune**, and 72 µs/row (about 107 scorer minutes) |
| GRU192 on ENS6 | −0.0001 |
| One-layer GRU256 / GRU224 (fit the budget) | −0.0003 / −0.0003 after fine-tune |
| Pair of GRU96s on different teachers | −0.0007; members correlate 0.9967 |
| Causal TCN student (labels) | 0.674 vs GRU 0.675 |
| minGRU ×4 (parallel recurrence), with/without long-memory init | +0.0001 / −0.0006 |
| Convolutional book encoder | +0.0008 |
| Separate per-instrument GRU memories, event or row clock | +0.0002 each; class 3 worse |
| Local attention over the last 128 recurrent states | −0.0004 vs a current-state control |
| Learned input normalisation / whitening / bilinear input layer | +0.0004 / −0.0002 / 0.0000 |
| Error-feedback fast-weight memory | −0.011 / −0.005 |

## 5.3 Objectives

| Experiment | Result |
|---|---|
| Row-weight exponent γ = 2 / γ = 0.5 | −0.0012 / −0.0016 locally; γ = 2 also −0.0011 public |
| 64-bin histogram auxiliary head | +0.0011 |
| Pure histogram (distributional) loss | −0.0023 |
| Exact joint-lattice head (uses the tick classes) | −0.0003; worse on class 3 |
| MSE + weighted-Pearson fine-tune loss | 0.0000 |
| Next-event auxiliary head | −0.0001 to −0.0007 |
| Auxiliary heads at other target offsets | 0.0000 |

## 5.4 Inputs and features

| Experiment | Result |
|---|---|
| Event flags, time since change, change-rate EMAs | −0.0005 |
| Cross-sectional block statistics | +0.0016 (early, label-trained model) |
| Input MLP, running extremes, volatility EMAs, deviation from running mean | −0.0016 to +0.0007 |
| Ordinal order-flow-like features | +0.0006 |
| Exact discrete book-state memory (36 features, residual model) | −0.0001 |
| Event-anchored i1 and trade changes since the last i0 event | −0.0003 |
| First-99-row prefix summaries / signed cross-instrument area | fail on screening data |
| Staged self-supervised input pretraining | −0.0011 / −0.0025 |

## 5.5 Training procedure

| Experiment | Result |
|---|---|
| Epoch count | 3 to 4 best with labels, 6 with distillation; more overfits the train period |
| 2,000-row chunks / interleaved chunk order / state replay / longer backward reach | 0.0000 / passes seed 0, fails three-seed confirmation / −0.0001 / fails |
| Dropout, weight decay, weight EMA, input jitter | 0.0000 |
| Event-density augmentation | +0.0001 to +0.0008 |
| Same-class sequence mixup | −0.0008 |
| Train-label stage before the fine-tune | +0.0003 B; public 0.66405 (no change) |

## 5.6 Adaptation, calibration and readouts

| Experiment | Result |
|---|---|
| Fine-tune on validation half A | **+0.0014 B; +0.0024 to +0.0033 public**. Adopted |
| Fine-tune label share α (0 / 0.25 / 0.5 / 1) | 0.6817 / 0.6824 / **0.6826** / 0.6816 |
| Fine-tune length / learning rate | 4 epochs at 3e-4 best |
| Joint train + validation from scratch | Equal to train-only; the focused stage is what helps |
| Ridge readout on current-row products | +0.0015 locally, **−0.00005 public** |
| Tree readout / frozen-layer probes | 0.0000 / ≤ +0.0006 with intervals crossing 0 |
| Interpolating or extrapolating the fine-tune weights | Best at the fine-tuned weights |
| AdaBN-style statistics, per-sequence scaling, prediction smoothing, level de-shrinkage | All worse |
| Class-specialist fine-tunes routed by tick class | +0.0006; class 3 unchanged |

## 5.7 Ensembles and deployment

| Experiment | Result |
|---|---|
| Two-model GRU+LSTM average | Public +0.002 (0.7× local); two pairs timed out at 61m57s when scored concurrently |
| 25 students | Median prediction correlation 0.9936; Caruana selection +0.0021 (used as teacher) |
| Full-budget pair ENS6 + LA16 (47 min projected) | +0.0004 B but −0.0003 train holdout: fails |
| Seed averages of one recipe | 0.0000 |
| int8 / bf16 weights | Storage compression only; no speed-up |

## 5.8 Using information we do not have at test time

| Experiment | Result |
|---|---|
| Delayed true labels (oracle, 16-row delay) | +0.131, but labels are never available at inference |
| Delayed labels reconstructed from LA64 / LA256 (r = 0.83 / 0.93) | −0.003 / −0.011 |
| Lookahead or bidirectional mask models for weights | Worse than causal P3 |
| Carrying state across test sequences | Forbidden by the rules |

# 6. Where the remaining error is

**The student matches its teacher.** A GRU128 reaches the ENS6 teacher almost exactly (final training
loss 0.0018). Students of the same teacher correlate 0.995 to 0.999. Capacity only helped on lookahead
teachers, whose targets a causal model cannot fully reach, and that help disappeared after fine-tuning.

**The missing information is in the future.** Comparing the causal ensemble with lookahead teachers on B:

- 88% of the LA16 gap and 86% of the LA64 gap sit on **quiet rows** (no i0 mid change, no trade), which
  hold 60% of the target variance. Rows with a mid-price change contribute only 0.0016 of the 0.061 gap.
- Decomposing predictions into sum (t0 + t1) and difference (t0 − t1) directions, the difference
  direction carries 94% to 98% of the teacher advantage.
- Replacing each sequence's mean prediction with the true mean would add +0.036 (B 0.681 → 0.717).
  Lookahead teachers know these levels better (correlation 0.87 to 0.93 versus 0.84 to 0.88); static
  summaries of the sequence do not.
- Within class 3 (48% of metric weight), 88% of the weighted variance is at |y/q| ≥ 2, so it is a question
  of tail direction. Our weighted sign AUC there is 0.79; LA64 explains about 49% of the variance
  against our 18%.
- The next i0 price event can be predicted causally (16-row arrival AUC 0.954, direction AUC 0.939), but
  feeding those probabilities to a readout adds only +0.0005 in class 3. Knowing the true next event would
  add +0.08 in class 3.

**Training on labels memorises.** A label-trained GRU128 scores +0.0165 better on its own training
sequences than on comparable held-out ones, about the size of the gap to first place. Teacher
memorisation is much smaller (+0.003 for the TCN teachers), which is one reason distilled students beat
label-trained ones.

**Our reading.** The causal error is anticipating when and in which direction the i0 book breaks out of a
quiet stretch, mostly for the coarse-tick class. Every change to targets, losses, capacity or training
schedule leaves that untouched, because none adds causal information about the next break.

# 7. Where we stand

- Best public 0.66442; locally the best validated pipeline reaches B 0.68487 (with a readout that did
  not transfer) or 0.68376 (without).
- Mapping back through the transfer fit, first place corresponds to roughly +0.008 to +0.010 more on
  all-validation for a train-only model. Our largest single gains were lookahead distillation
  (+0.005 locally) and mask weighting (+0.005 public); everything since has been below +0.0016 locally.
- Public seed noise for one recipe across three seeds was 0.0004 (0.66403 to 0.66442).
- A team merge (deadline 1 November 2026, 23:59 UTC) was considered. We decided to continue alone.
- Remaining time: submissions close 15 November 2026.

# 8. Questions for discussion

1. **Distillation from future-aware teachers.** Teachers that see 16 to 256 future rows score 0.74 to 0.94;
   the best causal student is 0.683, and better teachers do not give better students. Is there theory or
   practice (generalised distillation, learning using privileged information, distribution or ranking
   targets) for transferring more of what such a teacher knows into a causal model, or is 0.68 a sign we
   are at the causal limit for this input?
2. **Anticipating the next book move.** The gap lives on quiet rows, mostly in the coarse-tick class.
   Point-process ideas (Hawkes intensities, queue-reactive models) need physical queues, which the
   anonymised mixtures hide. Is there a principled way to recover the mixing (for example ICA or lattice
   methods on the discrete price changes), or a model of event direction that works on mixed coordinates?
3. **Surrogate loss for this metric.** We train weighted MSE with |y| × P(scored) weights. The pooled
   weighted Pearson with target-dependent weights is not decomposable per row. Is there a better-founded
   surrogate, or a known correction for the label-dependent weights?
4. **Period shift.** Validation is a later or different period (classifier AUC 0.979). Fine-tuning on it
   transferred at 1.7 to 2.4 times its local gain, which suggests the test period is closer to validation.
   Cross-sequence adaptation at test time is forbidden. Are there within-sequence, unsupervised adaptation
   methods worth trying that do not need labels?
5. **Model selection under noise.** B has been reused many times, public seed noise is about 0.0004, and
   the private set is separate. How should we pick the final submissions, and how much weight should the
   train-holdout and all-rows scores carry?
6. **Efficient capacity under a strict CPU budget.** About 87 µs per row on one EPYC core, of which our
   GRU128 uses about 35. Are there recurrent designs known to use extra compute well for this kind of
   sequence (low-rank, grouped, state-space), given that wider GRUs only helped before the fine-tune?
7. **Anything methodologically wrong.** In particular, our A/B halves come from the same period, and many
   decisions were made on B. Does any conclusion in Sections 5 and 6 look unsafe?

# 9. Reproducibility

Repository: private `wnn-connectome` (git, about 280 commits). Key files:

| File | Contents |
|---|---|
| `NOTES.md` | Chronological log: every experiment, score, and the public submission table |
| `DIAGNOSIS.md` | Bottleneck investigation and route map |
| `RESEARCH*.md` | Pre-registered protocols and their results, one pair per experiment |
| `connectome/model.py`, `train.py` | Model and training loop |
| `connectome/engine.py`, `export.py` | CPU inference engine and exporter |
| `scripts/tcn_teacher.py`, `teacher_preds.py` | Lookahead teachers and ensemble targets |
| `scripts/mask_model.py` | Scoring-mask model (P3) |
| `tools/ship.sh` | Train-only base → validation fine-tune → export → parity check → package |

Every reported number has a run directory under `runs/` with its arguments (`meta.json`), per-epoch
log and checkpoint. The best submission is `gru128_ens6_ftall_s2` (base `gru128_ens6_e6_s2`).

# Appendix: names used in this report

| Name | Meaning |
|---|---|
| A, B | Validation halves; fitting on A, scoring on B |
| P3 | Causal model of P(row is scored) |
| LA*L* | Teacher that sees *L* future rows (training only) |
| ENS6 | Six-member causal ensemble teacher selected on A |
| Class 0 to 3 | Tick-size classes, q = 0.125 / 0.241 / 0.469 / 0.657 |
| ftall | Fine-tuned on all validation sequences |
| Quiet row | No i0 mid-price change and no trade on that row |
