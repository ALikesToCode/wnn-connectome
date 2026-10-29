# Pretraining and augmentation audit, October 29

The submitted GRU does not use an externally pretrained foundation model. It is
initialized randomly, trained on teachers built from the supplied competition
data, then fine-tuned from its own checkpoint. The record supports keeping
distillation as a baseline. It does not support adding generic augmentation or
claiming that any remaining method will close the first-place gap.

## What was actually initialized

The best recorded submission, `gru128_ens6_ftall_s2`, uses:

1. `runs/gru128_ens6_e6_s2/meta.json`: empty `init`, six epochs, seed 2,
   `distill=ENS6`, `distill_alpha=1`, no validation training.
2. `runs/gru128_ens6_ftall_s2/meta.json`: initialized from that run's
   `last.pt`, four epochs, seed 2, half ENS6 and half labels, all supplied
   validation sequences, true validation mask, no train sequences.

Both metadata files have the input augmentation settings disabled. The all-valid
fine-tune includes B, so its B score is in-sample and cannot establish transfer.
The honest fine-tune comparisons train on A and evaluate on B.

`connectome/train.py` creates `SeqModel(cfg)` after seeding, and loads weights
only when `--init` is supplied. `scripts/tcn_teacher.py` creates its TCN from
scratch on the fitting training sequences. No external-model download or weight
loader was found in the training scripts examined. This is competition-data
distillation followed by a warm start, not evidence about external pretraining.

## What the measured comparisons support

The matched four-epoch GRU comparisons in `NOTES.md` give:

| Training target | Local B | Difference from labels |
|---|---:|---:|
| Labels | 0.67511 | 0 |
| Causal T12 teacher | 0.67796 | +0.00285 |
| Privileged LA16 teacher | 0.68024 | +0.00513 |

The lookahead teacher uses future inputs during training; the exported student
remains causal. This comparison supports the choice of distillation under that
protocol. It is a historical local comparison, not a replicated public ablation
of the final ENS6 model.

Longer lookahead is not monotonically better for the student: the four-epoch
LA32 and LA64 students score 0.68080 and 0.67930. Nor does copying a causal teacher
more accurately create a new learning signal. The ENS6 student's 0.68236 is
already close to its teacher's 0.68297. These observations limit the tested
recipes; they do not establish a ceiling for all causal models.

Augmentation has already been tested. Differences below are within the named
experiment, not a common-compute ranking across recipes:

| Treatment | Local B | Matched/reference B | Difference | Decision |
|---|---:|---:|---:|---|
| Per-sequence affine jitter | 0.67490 | 0.67511 | -0.00021 | No gain |
| Drop up to 20% of non-i0-event rows | 0.67587 | 0.67511 | +0.00076 | Below its +0.002 gate |
| Same density drop, online LA16 targets, six epochs | 0.68048 | 0.68089 | -0.00041 | Below its gate |
| Same-class sequence mixup, ENS6 recipe | 0.68160 | 0.68236 | -0.00076 | Fails paired gate |

The online teacher recomputed its targets on the augmented inputs, so stale
cached targets alone do not explain that negative result. Mixup preserved
sequence-wide mixing weights and original target-wise metric weights; pairing
within a class still does not establish that the mixed inputs describe a valid
market sequence. Invalid invariance assumptions are a plausible failure
mechanism, not a causal explanation established by these experiments.

The relevant records are the early feature/augmentation notes, the online-teacher
round, and the event-supervision/mixup round in `NOTES.md`. The auxiliary-event
head and teacher feature matching were also tested without a qualified gain.

## A distinct experiment that remains open

No dedicated self-supervised input-representation pretraining implementation was
identified in the inspected training code or research record. That is different
from distilling outputs, matching frozen teacher features, or adding the existing
next-event auxiliary head.

One candidate is a causal GRU initialized by predicting future input innovations
from the observed prefix, using only fitting training sequences, followed by
ordinary target training. Predicting changes rather than persistent raw levels
would address the trivial copy-current-input solution. This is a proposed
mechanism, not a measured improvement or an executable preregistration.

It should first be tested on a model learning from labels or a privileged target.
Applying it only before a pure ENS6 imitation stage retains the same causal
teacher target and can erase the initialization benefit.

Before execution, freeze the cohort, features, horizons, loss scaling, compute
budget, seeds, final-checkpoint rule and advancement criteria. Use:

- A random-initialized control with the same downstream training.
- An extra-supervised-training control with the same total update/compute budget,
  so a gain cannot be attributed merely to more optimization.
- A persistence baseline for the input objective and matched model seeds.
- Group-disjoint fitting and evaluation at every training stage, including the
  teacher and input statistics. Existing research-exposed sequences must not be
  described as a fresh holdout.
- End-to-end weighted target regression, both targets, train-period robustness
  and a fixed confirmation fold. Direction AUC or a frozen linear probe alone
  cannot decide whether the representation improves the submitted predictor.

The downstream head and recurrent state must use no future input at inference.
Any new candidate still requires export parity, standalone CPU timing and the
existing submission gates. A pretraining loss reduction is not a submission
criterion. A new split within one supplied period is not a substitute for a
genuinely new market period.

## What the papers do and do not establish

[TS2Vec](https://arxiv.org/html/2106.10466v4) learns timestamp representations with
hierarchical contrastive losses and augmented contexts. Its discussion explains
why generic transformation and cropping invariance can be inappropriate when
time-series distributions or semantics change. Its benchmark results motivate
representation learning, but its encoder and evaluation are not the causal GRU
submission protocol used here.

[Ti-MAE](https://arxiv.org/abs/2301.08871) studies masked reconstruction of embedded
time-series inputs and reports forecasting and classification results. Only its
abstract was reviewed here. It motivates a separate reconstruction hypothesis;
it does not validate the proposed input-innovation task, this dataset, the
weighted correlation metric, or the CPU deployment budget.

The broad documentation search did not cover the specific question adequately.
Focused retrieval returned the original TS2Vec methods text and Ti-MAE abstract.
Neither paper establishes an expected competition gain.

## Rules, validation and publication status

The authenticated rules/FAQ receipt from 10:01 UTC on October 29 says only supplied
train/validation market data may be used; public open-source pretrained models
are allowed if they contain no external market data. It also prohibits public
code/model/strategy sharing during the competition. Sources:
[rules](https://wundernn.io/connectome/docs/rules),
[FAQ](https://wundernn.io/connectome/docs/faq).
A later public retrieval returned empty content; it did not independently refresh
those rules. Receipt: `runs/r11_first_place/standing_20261029_1001_utc.json`.

The most recent authenticated standing check remains 11:01 UTC: 84/5574,
best 0.66442, first 0.67450. First place is unachieved. Neither this audit nor the
papers justify spending the three reserved submission slots. No training, model
download, export or submission was performed for this audit.

The complete source suite at `337f895` passed: 924 tests, two warnings, 208.13
seconds of pytest time, 212.83 seconds for the locked command. Evidence:
`runs/r11_first_place/main_preflight_tests.log` and
`runs/r11_first_place/main_preflight_execution.json`. The audit changes only
documentation; no source or tests were modified afterward.

The repository had no Git remote at this check. Local main can be fast-forwarded
to the verified work. A remote push requires the intended private destination;
the public market-agent repository is not a destination for this code.
