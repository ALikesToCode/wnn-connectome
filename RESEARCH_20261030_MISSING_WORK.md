# Missing-work audit — 2026-10-30

## Decision

The missing work is not another architecture, teacher, ensemble, export or gate.
Two pieces of evidence are still absent:

1. **A direct measurement of unused causal signal beyond the current recurrent
   state**, especially for the direction and size of the next i0 event on quiet
   class-3 rows.
2. **A fold-isolated evaluation of the complete training pipeline**, including
   teachers, student, adaptation, normalization and calibration. Existing OOF
   teacher experiments and repeated A/B scores do not provide this.

Neither item is a promised score improvement. The first decides whether new
model training has a factual basis. The second decides how much trust to put in
its evaluation. A genuinely new period or the organizer's hidden evaluation is
still required for an independent transfer estimate; no local partition can
recover the historical selection exposure.

## What is already complete

- The supplied metric, sampled parquet conversion, sequence resets and tested CPU
  export pass their checks. True-label predictions score 1, and the trained
  export closely matches FP32 inference. See
  `RESEARCH_20261030_SCORE_GAP_RESULTS.md:47-63`.
- The weakness is localized: class 3 carries 48.88% of metric weight and 67.90%
  of affine residual error; quiet class-3 rows are the largest concentration.
  This is a measured model weakness, not an irreducible-noise estimate.
- The future next-i0-event oracle is informative, but noncausal. It does not
  measure how much of that event is predictable from the past
  (`RESEARCH_20261030_BEHAVIOUR.md:83-109`).
- Existing production artifacts already have relevant export/parity/runtime
  checks. More CPU work without a better model does not address the score gap.
- On the tracked state at `fc6ff98`, the complete repository suite now passes:
  **1,610 tests in 248.26 seconds**, with the two existing NumPy/PyTorch and
  LightGBM warnings. Command:

  ```bash
  env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    .venv/bin/python -m pytest -q
  ```

  This closes the full-suite omission in the previous report. Any subsequent
  source change still needs its own verification.
- The upload queue remains empty because no candidate passed its accuracy and
  transfer gates. A submission is not itself the missing research step.

## Gap 1: direct incremental next-event signal probe

### Why prior experiments do not answer it

- The deleted Sol round-3 probe recorded causal 16-row arrival/mark-sign AUC and
  a small, uncertain downstream readout gain (`NOTES.md:866-872`). It did not
  test next-event size or compare state-only against state-plus-features. Its
  original feature code and detailed receipts were lost with `/tmp`
  (`NOTES.md:924-925`), so the surviving AUC numbers are not a reproducible
  implementation of the required test.
- The future-event oracle uses the realized event. It measures value of
  information, not causal predictability.
- Event auxiliary heads measure downstream WP after changing training, not
  held-out event log loss or size error beyond a frozen state
  (`NOTES.md:901-919`).
- Privileged-residual GRUs predict a lookahead teacher's residual, not the next
  event (`RESEARCH_20261030_RESIDUAL.md:10-17`). Their failure does not measure
  the conditional event signal.
- Tree/ridge residual readouts and the failed hard-specialist gate predict the
  final target or choose between models. They are indirect evidence, not the
  missing conditional event measurement.

### Smallest discriminating experiment

Use the frozen train-only `gru128_ens6_e6`; do not train a new backbone or
teacher. Advance it causally on every row and retain
`S = [h1, h2, prediction]`. For each row, find the first strictly later i0
price-block event and its 22-column jump. Do not impose a 16-row cutoff. Count
right-censored rows separately rather than silently dropping them from the
population accounting.

Fit one leading jump axis and every normalization statistic on fitting data
only. Measure next-event direction log loss and standardized size MSE. Use the
same fixed learner and inner-selection budget for four arms:

1. `S` only;
2. one frozen raw-causal feature dictionary `F` only;
3. `S + F`;
4. `S + permuted-F`, with F row alignment destroyed within sequence.

Recover the old Sol feature definition if possible. Otherwise predeclare one
dictionary from already audited causal transforms and limit the conclusion to
that dictionary. Do not search feature families after seeing outer results.

Fit on the chain-purged valid-A pool with inner whole-chain folds. Evaluate once
on valid B and the standard 400-sequence train holdout, explicitly labelled as
research-exposed cohorts. Use the same post-warmup, observed-next-event
population on both. Quiet class-3 rows are the primary stratum; class and future
event distance are evaluation-only labels. Report overall rows and B's true
scored-mask subset as guards, not as replacements for the primary endpoint.

A target-specific pass requires all of the following:

- `S + F` beats `S` on both cohorts for direction log loss or size MSE;
- the paired whole-chain interval clears zero after controlling the two primary
  endpoints (for example, Holm's procedure);
- the overall-row effect has the same sign without material degradation;
- the permuted-F placebo shows no comparable gain.

A pass justifies a separate cross-fitted downstream target-residual test. It
does not justify immediate submission. If F-only and S+F are both weak, this
feature family has not supplied the missing signal. If S alone predicts well
and F adds nothing, the tested information is already encoded or unusable by
this probe; stop repackaging it.

## Gap 2: fold-isolated full-pipeline evaluation

The existing OOF work is not a substitute:

- its folds permute sequences rather than recording chains
  (`connectome/data.py:127-137`);
- teacher targets are global arrays, without fold-local lineage
  (`scripts/teacher_preds.py:36-52`);
- the existing trainers can evaluate full validation or select checkpoints
  during fitting, which is incompatible with an untouched outer fold;
- the readout and mask stages have their own A/B/all conventions and statistics,
  so they must be included in the fold design rather than assumed safe.

Before any nested GPU run, implement a synthetic fold-isolation preflight that
fails on:

1. an outer chain appearing in any teacher, student, P3, adaptation, readout or
   normalization fitting role;
2. stale or wrongly ancestral teacher-target/checkpoint hashes;
3. any outer score being opened before final evaluation;
4. non-fold-local preprocessing or readout statistics;
5. `best.pt` selection on an outer fold instead of the fixed final recipe;
6. incorrect warmup/true-mask handling or averaging fold correlations instead
   of pooling the six global metric moments.

Then freeze one exact recipe and use whole-chain outer and inner folds. Teacher
targets on the student's own fitting sequences are part of the production
algorithm and need not be OOF; outer chains must nevertheless be absent from
every fitting and calibration stage. Use true validation masks only for final
outer scoring. Refit P3 when it is part of the fitted pipeline, and keep train
P3 scores as a separate secondary diagnostic.

A 2x2 nested run is the minimum retrospective design for one frozen recipe, not
a definitive test and not a way to make reused data pristine. It should be run
when a trustworthy reduced-development baseline is needed or when a candidate
has earned confirmation—not merely to spend GPU time on the current plateau.

## Gap 3: promotion and final submission evidence, only after a signal passes

A real candidate still needs, in order:

1. the incremental causal-signal result above;
2. a cross-fitted downstream residual/WP improvement beyond the current model;
3. matched-seed and whole-chain confirmation, including all-row and hidden-mask
   robustness rather than only the visible scored subset;
4. fold-isolated full-pipeline evaluation for the frozen candidate;
5. production export parity, determinism, one-CPU runtime, package-size and full
   repository checks;
6. only then an upload and an official result check.

The current best artifact stays unchanged while these gates are unmet. The last
recorded account status is rank 86/5584 and best public score 0.66442 at the
October 30 00:31 UTC check (`NOTES.md:1305-1310`). A new public-page retrieval
returned no content and a direct HTTP attempt timed out during this audit, so
the current rank and leaderboard gap remain unverified. Recheck the official
page before the next submission decision; do not invent a newer standing.

## Do not repeat before the missing measurement

- stronger or longer-lookahead teachers and residual distillation;
- event or future-input auxiliary losses evaluated only through downstream WP;
- larger GRUs, generic attention/hybrid architectures or same-teacher ensembles;
- more hard-example specialists or sweeps of the failed causal gate;
- another future oracle, raw-only AUC report or label-informed router presented
  as causal evidence;
- another public upload without a qualified candidate.

## Immediate next action

Pre-register and implement the frozen-backbone `S` versus `S + F` next-event
probe, with synthetic causal-prefix, target-alignment, censoring, partition and
placebo tests. Run the probe before any new full-model training. Its outcome,
not another architecture preference, should decide the next research branch.
