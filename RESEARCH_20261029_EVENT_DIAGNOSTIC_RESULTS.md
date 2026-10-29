# Fixed-horizon student diagnostic outcome

The frozen training gate fails. The existing LA64 student is worse than LA32 on
dense rows, and the middle-minus-dense contrast is positive, including within class
3. However, the 17-64-row benefit has a confidence interval that includes zero.
This is partial support for timing-dependent effects, not sufficient evidence for
the predeclared useful tradeoff. Retire this dense-overreach rationale under its
fixed decision rule: no event-teacher training, alternative-bucket rescue, new B
look, export or submission follows from this test. First place remains unachieved.

The [protocol](RESEARCH_20261029_EVENT_DIAGNOSTIC.md) was committed as `ee3faa5`
before evaluation and remains unchanged. The implementation is `1a30a52`. The
manifest was frozen and verified before inference. Both existing students were
evaluated serially from 11:52:34 to 11:52:47 UTC on October 29; the entire command,
including the bootstrap and output writing, took 12.57 seconds. No model was fitted.

## Fixed results

All differences are LA64 minus LA32. Scores use FP32 predictions with TF32 disabled,
clipped global weighted Pearson, and P3 times absolute clipped-label weights. The
same 400 reference sequences and rows 99-19935 are used in both models. There are
396 known chains. Intervals use 10,000 shared chain draws, seed 2026102904.

| Primary comparison | LA32 score | LA64 score | Difference | Conditional 95% interval | Gate |
|---|---:|---:|---:|---:|---|
| Dense, next event 1-16 rows | 0.7790086 | 0.7778671 | -0.0011416 | [-0.0018630, -0.0004393] | Dense harm passes |
| Middle, next event 17-64 rows | 0.5274160 | 0.5292219 | +0.0018059 | [-0.0005737, +0.0043880] | Benefit fails |
| Middle-minus-dense contrast | — | — | +0.0029475 | [+0.0008072, +0.0052748] | Contrast passes |
| Class-3 middle-minus-dense contrast | — | — | +0.0044902 | [+0.0007382, +0.0083414] | Within-class contrast passes |

Both target point estimates lose in the dense bucket (-0.0013747/-0.0009084) and
gain in the middle bucket (+0.0011302/+0.0024817). Neither target's middle interval
has a positive lower endpoint. Class-3 middle gain is +0.0023167, with interval
[-0.0018121,+0.0065273]. These descriptive results do not override the failed gate.
No required score or bootstrap draw is degenerate.

The failure is uncertainty about a positive middle-bucket benefit, not evidence of
zero or negative benefit. The contrast cannot replace that condition after seeing
the results. Nor does this test reject every possible event-based teacher or prove
an architectural ceiling. It stops the specific training decision frozen here.

## Corrected population accounting

Combined P3 times absolute clipped-label mass across both targets is distributed
as follows. The denominator includes all rows, with excluded regions explicit:

| Region | Share |
|---|---:|
| Next observed event 1-16 rows | 63.5071% |
| Next observed event 17-64 rows | 21.2797% |
| Next observed event greater than 64 rows | 13.9478% |
| No observed next event, right-censored | 0.0851% |
| Excluded warmup, first 99 rows | 0.8148% |
| Excluded final 64 rows | 0.3655% |

The JSON retains separate target masses, class tables, all-row-weight scores,
excluded-row counts and the observed-over-64/right-censored results. Correlations
are calculated from pooled moments; bucket correlations are not additive and cannot
be averaged using these mass shares to obtain the global score.

## Verification and interpretation

The diagnostic passes 32 focused synthetic CPU tests and Ruff. Tests cover exact
16/64 boundaries, strictly-next events, empty event sequences, the final eligible
row, both-target mass conservation, direct weighted-correlation agreement, shared
chain draws, class-3 degeneracy, provenance mismatches and exclusive output files.
The source and test files contain 348 and 319 lines. Production model, training and
export code were unchanged; the prior 892-test full suite is a separate earlier
checkpoint, not a full-suite claim for this commit.

An independent calculation materialized the sampled chain rows and called the
organizer-compatible scalar moment scorer for all 10,000 draws. Its four primary
point estimates agree within 3.4e-16 and intervals within 1.9e-15. The exact holdout
IDs and NPZ content hash also match. Source, checkpoint, metadata, small input
hashes and large input metadata fingerprints passed before and after evaluation.
Hashes of the evaluated X/Y/P3 cohort bytes are recorded; P3 hashes its original
float16 representation. No deployment parity or CPU scoring benchmark was run,
because no candidate was created.

The reference set has already been used in direction and residual probes, and is
not chain-disjoint from backbone training. Tick classes are label-derived oracle
strata. Future event distance is privileged retrospective information. The intervals
condition on one matched seed pair and this reused cohort; they omit broader
research selection, model-seed and future-period uncertainty. A local contrast is
not a public-score gain and does not close the 0.01008 public gap observed at 11:01 UTC.

The representation review's broader negative probes also have limited scope:
small additions to a target-0 direction AUC task do not bound end-to-end weighted
regression. Its k=4 argument assumes event independence that was not established;
observed-event-only delay averages omit terminal censoring. A future teacher would
need a matched architecture and an explicit distinction between informative future
timing and adaptive state selection. Those experiments were not run here.

Retained evidence under `runs/r11_first_place/`:

- `event_student_plan.json`, `event_student_preparation.json`: frozen constants,
  current input/source signatures, cohort IDs and verification receipt.
- `event_student_eval.json`, `.npz`, `.log`: all scores, masses, per-sequence moments,
  shared bootstrap draws, degeneracy flags and content hashes.
- `event_student_execution.json`: exact command, start/end UTC, exit code and log hash.
- `event_student_independent_check.json`: independent four-statistic reconstruction.
- `event_student_literature_receipt.json`: primary-source retrieval and coverage limits.

The best recorded public score remains 0.66442; the last official check was rank
84/5574 at 11:01 UTC, against first place 0.67450. No new upload or scoring result
is claimed. Today's remaining three slots stay reserved; no measured winning model
has been established by either of the completed research lanes.
