# First-place investigation — 2026-10-29

The objective is now verified first place. The public leaderboard is feedback, not
proof of a final win: the official rules determine winners on a separate private
dataset. Do not close the objective on a local score, a diagnostic, or an upload.

## Official checkpoint

The account check at 11:01 UTC shows rank **84/5574**, best **0.66442**, first
**0.67450**, second **0.67444**, and third **0.67387**. The gap to first is **0.01008**.
Today's two scores remain 0.66442 and 0.66405, both with scoring time 25m41s.
The account shows **2/5 today**, with no submission still scoring. No additional
upload was made; three slots remain reserved for a qualified improvement.

The rules and FAQ were read again in the authenticated browser. They confirm:

- Only the supplied train/validation data; no private sharing between participants.
- Deterministic causal inference with state reset on each sequence, including warmup.
- One CPU core, 16 GB RAM, no GPU, and 60 minutes for the complete scoring run.
- A hidden test mask; evaluate additional held-out moments, not only the visible mask.
- Five submissions daily, shared within a team. Team formation ends November 1 at
  23:59 UTC; joining is final. No team action or contact is authorized by this experiment.

Retain the stricter operational limit of about 40 minutes standalone and at most
two submissions scoring concurrently. Local correctness and CPU parity must pass
before an export can enter the submission plan.

Sources: [leaderboard](https://wundernn.io/connectome/leaderboard),
[rules](https://wundernn.io/connectome/docs/rules),
[FAQ](https://wundernn.io/connectome/docs/faq).
Browser receipts: `runs/r11_first_place/standing_20261029_1001_utc.json` and
`runs/r11_first_place/standing_20261029_1101_utc.json`. The later check found no new
finished score or upload; the rank moved from 83 to 84 as the leaderboard changed.

## Candidate discovery

Both training-objective and causal-representation reviews have returned. Previous
negative results remain binding for the tested recipes, but do not establish a
universal causal limit or prove that a frozen probe captures an end-to-end mechanism.

The first selected experiment replaced the label half of valid-period fine-tuning
with fixed LA64 targets. Its mechanism and gates remain frozen in
[the protocol](RESEARCH_20261029_LABEL_HALF.md). The six matched runs now fail stage one:
mean masked-B gain +0.0001799 versus a +0.0007 requirement, an interval crossing zero,
and all three pairs losing on all-row B and the P3-weighted train holdout. No reverse
fold or submission follows. See [the outcome](RESEARCH_20261029_LABEL_HALF_RESULTS.md).

The representation review proposed an event-clock teacher. Its teacher bucket
comparison did not measure the claimed student tradeoff and had inclusive-boundary
and censoring problems. A separately [pre-registered diagnostic](RESEARCH_20261029_EVENT_DIAGNOSTIC.md)
now compares the existing matched LA32/LA64 students on 400 research-exposed training
holdout sequences. Dense harm and the within-class contrast are supported, but the
17-64-row benefit interval includes zero, failing the fixed training gate. No event
teacher or submission follows; see [the result](RESEARCH_20261029_EVENT_DIAGNOSTIC_RESULTS.md).
Neither completed lane establishes a qualified improvement or a winning route.

One literature direction concerns explicit uncertainty in recurrent state estimation:

- [Recurrent Kalman Networks](https://proceedings.mlr.press/v97/becker19a/becker19a.pdf)
  use a learned latent observation, uncertainty, locally linear transitions, and
  factorized observation-memory covariance. This makes the update inexpensive without
  a dense matrix inverse. The paper mainly establishes uncertainty estimation and
  modest prediction improvements on state-estimation tasks, not financial regression.
- [Switching Recurrent Kalman Networks](https://arxiv.org/html/2111.08291v2) model
  multimodal dynamics. Their trajectory-mode argument does not establish an advantage
  for this deterministic weighted conditional-mean forecast.
- [Discriminative Kalman filtering](https://arxiv.org/abs/1608.06622) motivates learning
  a low-dimensional state conditional on high-dimensional observations. Consecutive
  GRU predictions already share history and cannot simply be treated as independent
  measurements; doing so would count the same evidence repeatedly.

These are hypotheses, not a chosen training run. Simple prediction smoothing already
failed locally. A filtering experiment would need to identify a distinct mechanism,
avoid repeated-observation evidence inflation, preserve useful fast updates, and beat
a matched control. It must be specified before inspecting its evaluation outcomes.

The broad gateway query returned unrelated cached Hawkes material, which was excluded.
Focused gateway retrieval supplied the papers above; the RKN main text was available,
the switching paper was truncated in its methodology, and the original discriminative
filter was available as an abstract. No external dataset or participant solution was
used. Retrieval evidence: `runs/r11_first_place/research_receipt.json`.

A further primary-source check found
[time-series privileged-information theory](https://proceedings.mlr.press/v151/k-a-karlsson22a/k-a-karlsson22a.pdf). Its lower-variance
guarantee assumes a linear Gaussian Markov system and unweighted squared error.
The paper also gives a misspecified example where composing dynamics introduces bias,
and experiments where longer privileged rollouts lose accuracy. Anonymous mixed inputs,
outcome-dependent weights and nonlinear recurrent states do not establish its assumptions.
A linear rollout of an unchanged frozen state would still be a linear readout of that
state; a new information pathway or a justified regularization effect would be needed.
This is an applicability limitation, not a measured rejection of nonlinear dynamics models.
No additional experiment was selected from the paper. Evidence and retrieval gaps are in
`runs/r11_first_place/label_half_literature_receipt.json`.

## Completed follow-ups and current allocation

The supplied-data input-pretraining experiment is now complete. It learns its
input objective, reducing prediction error by 56.2 percent versus persistence,
but loses 0.00112 and 0.00250 on the primary target score against its two controls.
The fixed screen fails; the reserved cohort and validation were not opened.
See [the measurements](RESEARCH_20261029_INPUT_PRETRAINING_RESULTS.md).

The learned error-feedback memory experiment also completed. Its CPU overhead
passes the fixed limits, but its target score loses 0.01093/0.00529 to the base in
two adapter-held-out cohorts. Both intervals exclude zero on the harmful side.
It beats a weaker memory control, which does not meet the base-relative criterion.
See [the measurements](RESEARCH_20261029_FAST_MEMORY_RESULTS.md). Neither completed
experiment qualifies for the three remaining public slots.

A full-backbone class-routing proposal would repeat much of an earlier experiment.
`gru128_ens6_ft_tick0..3` are separate complete GRU128x2 checkpoints, with no frozen
parameters; all eight recurrent parameter tensors changed in every specialist.
Each received two full resampled epochs on its class with LA16ENS, alpha 1 and
lr 0.0003. `scripts/class_route_eval.py` selects a whole specialist using a causal
first-99-row router. Its pooled gain was only +0.00057, with class-3 gain +0.00063.
The production routing runtime was not certified. These were whole-model
fine-tunes, not shared-body readout heads.

From-scratch specialists remain untested. A fair experiment would compare pooled
and independent models with the same class-homogeneous batches, data exposure
and schedules. No retained measurement currently demonstrates that pooling during
representation formation causes a recoverable loss of the required size. A poor
class-3 score is insufficient evidence for finer causal subgroups. Likewise, the
gradient-horizon diagnostic measured omitted derivatives and failed an allocation
gate; it did not measure harmful overlap training or establish a useful Adam step.

No further full-model experiment is selected from these findings. This is an
allocation decision under limited evidence, not a claim that the causal optimum
has been reached. Preserve the existing production model and the remaining
submission slots; do not relabel one of the failed fixed recipes as a new route.
The verified-first-place objective remains open. No team contact, joining,
participant-code inspection, or external-data acquisition has occurred.

## Solo research allocation

Continue solo research. Team discovery and formation are outside the current
scope, including the November 1 deadline. The historical team route in DIAGNOSIS.md
is not an active recommendation.

Per-row normalization of the learned inputs to both ordinary GRU layers has now
completed its fixed whole-model experiment. Fixed input whitening, raw-feature
causal scaling and minGRU did not isolate this operation. The matched ordinary,
affine-only and LayerNorm fits used identical ordinary initialization, targets,
data order and updates. LayerNorm's P3 gains +0.00038789 / +0.00044780 miss both
+0.0005 gates despite positive per-target, all-row and teacher-unlinked changes.
Both primary intervals include zero. No confirmation, B evaluation or submission
follows. See [the measurements](RESEARCH_20261029_BOUNDARY_NORM_RESULTS.md).

Chunk-order interleaving has now completed its fixed comparison. Both blocked
REFRESH and four-batch INTERLEAVE replay the full raw prefix under current weights,
separating the order contrast from that refresh operation. All nine six-epoch
LA16 fits completed, and the ordinary BASE reproduces the prior control bitwise.
The seed-zero screen passes with +0.00116506 / +0.00104434 P3 versus BASE / REFRESH.
The prescribed three-seed confirmation does not replicate those gains: reserved
P3 differences are -0.00004376 / -0.00007755, with both intervals crossing zero.
Every efficacy/guard condition fails against both controls; finite-value checks
pass. Training takes about 4.4 times the ordinary cost without a confirmed gain.
Park this fixed recipe; no seed, learning-rate, pool or horizon sweep, B evaluation,
production fine-tune, export or submission follows. See
[the measurements and limits](RESEARCH_20261029_CHUNK_ORDER_RESULTS.md).
No winning replacement has been established. The first-place objective remains open.
