# Public transfer and the next controlled experiment

## Standing before the two October 29 results

At 2026-10-29 04:51 UTC the official leaderboard showed alikestocodes at rank 92/5564 with
0.66404. Third place was 0.67387: a 0.00983 gap. The seed-2 and train-label submissions
were still scoring. Three daily slots remain reserved; neither local fit nor a pending
submission establishes a leaderboard improvement.

The saved final-stage recipes contain a confound: seed 0 uses warmup fraction 0.10,
whereas seeds 1/2 and the train-label candidate use 0.03. The same difference occurs
between their A analogs. Other active fine-tune arguments and feature-normalization
buffers match. The shortened ramp changes total learning-rate exposure by about 7.75%.
It may affect results, but no matched result yet establishes its contribution. See the
correction recorded before the public results in NOTES.md.

The next local control is fixed: `ftA_ens6base_ENS6_w003_s0`, initialized from
`gru128_ens6_e6/last.pt`, with the existing four-epoch valid-A recipe and warmup 0.03.
Compare it with `ftA_ens6base_ENS6_a0.5_s0` and `ftA_trlab_s0`. Their two contrasts
separate final-stage warmup from the train-label initializer. Keep the pre-registered
public advancement threshold of 0.6650; do not reinterpret it after the result.

## Official results and decision

At 05:13 UTC both results were finished (25m41s each). Seed 2 scored 0.66442, a new
best and rank 81/5564. The train-label model scored 0.66405 and failed its unchanged
0.6650 threshold. Both scores fell inside their pre-registered prediction intervals.
Drop the train-label stage. The three public base-recipe scores span 0.00039, with
the warmup qualification above; the minimum paired mean replacement gain stays
0.0015. Third place remains 0.67387, leaving 0.00945 to close.

The feature experiment therefore uses `gru128_ens6_e6/last.pt` and warmup 0.10,
with `ftA_ens6base_ENS6_a0.5_s0` as its ordinary control. The missing warmup 0.03
control is still useful for interpreting the earlier local gain, not for reopening
the failed public decision. All three remaining public slots stay reserved.

## What the primary literature supports

[DAIN](https://arxiv.org/html/1902.07892v2) learns input shift, scale and gating for
nonstationary time series. Its financial GRU experiments benefit from adaptive shift
and scale, while gating adds no further GRU gain. The method is sensitive to separate
learning rates for its components. Its window statistics are valid for a forecast at
the window end; computing statistics over our entire sequence for every row would
use future inputs and violate this task's causal prediction requirement.

[LOBCAST](https://arxiv.org/html/2308.01915v2) tests order-book classifiers across
multiple datasets and periods. Strong performance on FI-2010 does not reliably
transfer to newer data, and engineered stationary features do not consistently beat
raw inputs. Joint adaptive feature/temporal normalization is promising in that study,
but its classification datasets and physical book coordinates differ from our masked
weighted-correlation task with anonymous mixed inputs. These papers motivate a test;
they do not predict its gain or justify importing external data.

The current model retains all raw inputs and differences, followed by an invertible
fixed affine normalization. There is no clipping at this stage. Prior EMA deviations,
expanding means, volatility summaries, global statistics adaptation and affine jitter
already failed their gates. The remaining hypothesis concerns an explicit scale
interaction before recurrent compression, not recovery of discarded information.

## One bounded causal-scale test

Only after the official results and the missing warmup control, choose the initializer
by this fixed rule: use `event_control_s0` with warmup 0.03 only if the public train-label
score reaches 0.6650 and its matched local contrast improves masked and all-row B without
a train-holdout loss above 0.0005. Otherwise use `gru128_ens6_e6` with warmup 0.10.
The ordinary control is the existing A fine-tune of that initializer at that schedule.
Compare two seed-0 A fine-tunes:

- Both preserve the raw path and its feature-normalization buffers exactly.
- From the globally normalized current 112 inputs, maintain an EMA mean and one
  innovation-energy EMA per existing XS_GROUPS block. Fix both rates at 0.01.
- Initialize mean to the first row and energy to one. At each row update the mean,
  form innovation `e`, update group energy `v` from mean squared innovation, and use
  conservative scale `s = sqrt(0.5 + 0.5*v)`.
- Treatment projects `[e/s, log(s)]`; the equal-size feature control projects
  `[e, log(s)]`. Both projections have zero-initialized weights and bias and add to
  the existing input projection before SiLU. Each adds 16,128 parameters.
- Carry statistics across chunks, reset at sequence starts, and use no future rows.

Before training, verify exact initial baseline parity, full/chunk/row equivalence,
reset behavior, future-perturbation causality, and checkpoint round trips. Reject
export until a matching CPU runtime has been implemented and verified.

Use final checkpoints and a common FP32 evaluator. The continuation gate is fixed:
masked B gain >=0.002 versus the ordinary control and >=0.001 versus the feature
control; unlinked B gain >=0.001 versus ordinary and positive versus feature control;
no all-row B, all-row unlinked B or P3-weighted train-holdout loss exceeding 0.0005;
a positive paired chain-bootstrap lower bound on masked B; neither target loses more
than 0.0005 versus ordinary. B contains 937 sequences; 826 remain after removing known
A-chain links. B has been repeatedly reused and is not a fresh confirmation set.

Failure closes this particular test without a horizon sweep, replication, export or
submission. Passing earns matched-seed confirmation before production qualification.
Public replacement still requires the pre-registered matched three-seed mean gain,
at least 0.0015 and at least twice the recorded public variability. All submissions
also require float32 export parity, an unpacked smoke test and a runtime safely under
40 minutes alone. No additional public slot is allocated by this research protocol.

## Warmup control outcome

The missing control completed all 1,120 planned updates. A common FP32 evaluation
with TF32 disabled gives:

| Final A checkpoint | Masked B | All-row B | Masked unlinked B | All-row unlinked B | Train holdout, P3 |
|---|---:|---:|---:|---:|---:|
| Base, warmup 0.10 | 0.683760 | 0.525395 | 0.688821 | 0.531306 | 0.670974 |
| Base, warmup 0.03 | 0.683755 | 0.525468 | 0.688846 | 0.531394 | 0.670977 |
| Train-label initializer, warmup 0.03 | 0.684038 | 0.526780 | 0.689082 | 0.532686 | 0.671954 |

Shorter warmup changes masked B by -0.0000054; its paired chain-bootstrap 95% interval
is [-0.0000756, +0.0000590]. The train-label initializer at matched warmup gains
+0.0002834, with interval [-0.0002457, +0.0007613]. These intervals condition on fixed
checkpoints and do not account for repeated validation selection. The warmup change
has no useful measured benefit and does not explain the small local initializer gain.
Neither result changes the failed public advancement decision.

Evidence: `runs/ftA_ens6base_ENS6_w003_s0/stdout.log`,
`runs/r9_public_followup/warmup_robustness.json`, and
`runs/r9_public_followup/warmup_eval.log`. The evaluation receipt records checkpoint
and source hashes, all cohort scores, and the paired comparisons. The new evaluator's
14 focused CPU tests pass, including metric equivalence, soft weights, and rejection
of invalid cohorts and contaminated initializer ancestry. The causal-scale test retains the original
warmup-0.10 ordinary control; no threshold changed after these observations.


## Causal-scale outcome and qualification

Both pre-registered seed-0 arms completed all 1,120 updates from the same plain
initializer, with warmup 0.10 and 243,330 parameters each. The common FP32 results are:

| Final A checkpoint | Masked B | All-row B | Masked unlinked B | All-row unlinked B | Train holdout, P3 |
|---|---:|---:|---:|---:|---:|
| Ordinary control | 0.683760 | 0.525395 | 0.688821 | 0.531306 | 0.670974 |
| Unscaled feature control | 0.683758 | 0.525428 | 0.688863 | 0.531382 | 0.670983 |
| Scale-normalized treatment | 0.683803 | 0.525439 | 0.688929 | 0.531400 | 0.671021 |

The treatment gains only +0.0000431 masked B versus ordinary and +0.0000450 versus
the equal-size feature control. Their paired chain-bootstrap 95% intervals are
[-0.0001660, +0.0002667] and [-0.0000310, +0.0001395]. Unlinked B improves +0.0001081
versus ordinary. The required gains of 0.002, 0.001 and 0.001, respectively, all fail,
as does the positive lower confidence bound. The robustness and per-target loss
checks pass, but cannot compensate for failed improvement criteria.

**Close this fixed branch/fine-tune test.** No replication, horizon sweep, CPU export
implementation or public submission follows. The conclusion applies to this specific
causal-scale branch and A-fine-tune protocol. No top-three replacement is established.

Evidence: `runs/r9_public_followup/causal_scale_plan.json`,
`causal_scale_robustness.json`, `causal_scale_gate.json`, and `causal_scale_eval.log`
in the same directory; training logs live in `runs/ftA_cscale_{unscaled,normalized}_s0`.

## Verification and final state

The full suite at source commit `c9eac47232744575e39b3286032556a28812def4` passed
**760 tests in 210.62 seconds**, with the two existing NumPy/PyTorch and LightGBM
warnings. Causal-scale focused tests passed 63 cases including three CUDA cases.
New-module and evaluator lint passes; model/train retain their prior lint diagnostics.
No changed source file exceeds 1,000 lines; the largest is train.py at 815.
See `runs/r9_public_followup/full_suite.log` and `verification.json`.

Independent review found and closed two boundary defects before the experiment:
shared checkpoint semantics and branch modes are validated before warm-start mutation;
the evaluator checks every recorded initializer ancestor for B exposure and fixed
holdout configuration. It preserves exact best.pt/last.pt paths and rejects cycles or
missing provenance. The existing warmup comparison ancestry is documented separately
in `warmup_initializer_lineage.json`, linked to the score receipt by hash. Current
ancestor hashes cannot prove historical bytes, and this metadata audit does not
verify distillation-teacher data lineage.

At 05:43 UTC the official page still shows 2/5 used, no job scoring and rank 81/5564
with best score 0.66442. All three remaining slots stay reserved. NOTES.md records
both finished results and the unchanged submission decisions. No additional archive
was uploaded, no code was shared or pushed, and the top-three goal remains unachieved.
