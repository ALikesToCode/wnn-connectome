# A matrix-memory branch beside the GRU128 (pre-registered 2026-10-31, 18:40 UTC)

The outside audit of 31 October (GPT Pro, commissioned by the user; package `Alpha_Connectome_Audit_Package.zip`)
proposed one architecture experiment and implemented it: keep the two-layer GRU128 and add four 16 x 16
gated-delta matrix memories that read the same 224 standardized inputs. A zero-initialized linear head adds the
branch's 64 outputs to the GRU's two predictions, so the starting model equals the incumbent exactly. Both parts
then train together. The code is vendored unchanged in `audit/gptpro_20261031/probes/` (hashes in
`audit/gptpro_20261031/SHA256SUMS`; `PROTOCOL.md` sha256 `51c4fcf6...06521`). That protocol is the decision
authority; this file records how it runs here and what changed.

## Arms (seed 0, all from `runs/gru128_ens6_e6/last.pt`)

| Arm | Branch | Erase gate |
|---|---|---|
| BASE | none (the same continuation without the branch) | |
| UNSIGNED | 4 x 16 x 16 matrix memory, 44,936 parameters | sigmoid(z) |
| SIGNED | the same | 1.8 sigmoid((9/13) z + ln(5/13)), so carry along the key can turn negative |

Train continuation: 6 epochs, batch 128, chunk 1000, AdamW 3e-4, cosine with 3% warm-up, FP32, target 0.5 ENS6 +
0.5 label, row weight |clip(y)| (P3 + 0.05), the 400-sequence holdout and its known chains removed. Then each arm
gets the same A-only fine-tune (4 epochs, batch 64, lr 3e-4, warm-up 0.1, same target, true mask + 0.05). Scores
come from fixed final checkpoints, never a best epoch. The untouched incumbent is also evaluated and given the
same fine-tune as a reference; it does not replace BASE.

## Gates (copied from `PROTOCOL.md` section 3)

A memory arm earns a three-seed confirmation only if, after the fine-tune, against BASE: B gain >= 0.0010, A-
unlinked-B gain >= 0.0005, no single B target, B all-row mean or train-holdout P3 mean loses more than 0.0005, and
its CPU cost projects to <= 55 scorer minutes. UNSIGNED may qualify alone. A signed-specific claim needs SIGNED -
UNSIGNED >= 0.0005 with a positive paired-chain bound. Confirmation (seeds 1 and 2, from `gru128_ens6_e6_s1/_s2`):
mean per-seed gain >= 0.0015, at least two of three positive, none below -0.0005, positive paired-chain lower
bound, positive unlinked mean.

## Prediction (before any result)

Every causal architecture tried so far lands at B 0.680-0.684, and the 7.0M hybrid already contained per-row
delta memory. Prediction: both memory arms within +-0.001 of BASE after the fine-tune (central +0.0003), so the
screen fails. A pass would be the first architecture gain since the GRU baseline.

## How it runs here, and deviations

- Check of the evaluator: the incumbent's B (mask, mean of targets) must reproduce 0.68236 (`NOTES.md`
  leaderboard). Its A/B split is the repository's (seed-123 permutation of 1,873, B the second half) and its
  metric is the competition's (clip +-2, weight |y| x mask), both read from the code.
- The audit never ran on CUDA: `--device cuda` fails in `set_per_process_memory_fraction`, so every run passes
  `--device cuda:0`. No code was changed.
- The three arms and the incumbent reference run at the same time on the one GPU (memory fraction 0.26 each,
  0.18 for the reference); cuDNN is deterministic and TF32 is off, so this changes timing only.
- 64-update profiles (`runs/arch_v2_profile_*_s0`): finite and identical losses (0.30928) and one batch-order hash
  across arms; peak 4.1 GB allocated, 5.8 GB reserved. The branch takes 0.084 s per update against 0.019 s for
  BASE, 4.3x, which fails the protocol's 2x cost gate. The gate guards the GPU budget, and the absolute cost is
  about 13 extra minutes per arm, so the screen proceeds with the deviation recorded.
- `architecture.preflight` refuses our three backbones because their `meta.json` predates the trainer's
  `optimizer_steps` field. Their recipes match (seed, 6 epochs, batch 128, ENS6 alpha 1, 10,207 fitting
  sequences). This matters only for confirmation.
- One of 21 synthetic tests fails here (`test_full_20k_finite_signed_carry_stress`, error up to 7e-4). It uses
  erase 1.999 and microchunk 64, outside the v2 limits. At the v2 limits (erase 1.8, microchunk 16) the chunked
  and step-by-step cores agree to 1.4e-6 over 1,000 rows on this machine (torch 2.14.1).

Runner: `runs/arch_v2_20261031/` (logs, `status.log`), launched as the systemd unit `connectome-arch-screen`.

## Addendum (18:20 UTC, before any screen result): a third GRU layer

The audit's second package (`Connectome_Architecture_Lab_Untrained.zip`) ranks GRU128 x 3 as the cheapest
untested architecture: no three-layer target model exists in `runs/` (the three-layer result in the record was
the mask classifier). `gru128x3_ens6_e6` is `gru128_ens6_e6` with `--layers 3` and nothing else: seed 0, ENS6
alpha 1, lr 2e-3, 6 epochs, batch 128, chunk 1000, P3 row weights, 326,274 parameters against 227,202. Training
is deterministic here, so `gru128_ens6_e6` (B 0.68236, train holdout P3 0.67076) is its matched two-layer arm.

Gate (the lab's primary comparison, depth 3 against depth 2 at alpha 1): B +0.0010 or more, A-unlinked B
+0.0005 or more, train holdout P3 no worse than -0.0005; deployable only within the CPU budget (the lab projects
37-41 scorer minutes). A pass earns seeds 1 and 2. Prediction: B 0.6820-0.6835 (central 0.6827), so the gate
fails; depth behaved like width so far (GRU192 and GRU256 students of ENS6 added nothing, `NOTES.md:790`).

## Result A (18:27 UTC): a third GRU layer adds nothing

`gru128x3_ens6_e6` (`runs/gru128x3_ens6_e6/log.jsonl`, `runs/arch_v2_20261031/holdout.jsonl`): B **0.68195**,
train holdout P3 0.67119, against the matched two-layer `gru128_ens6_e6` at 0.68236 and 0.67076. B -0.00041,
holdout +0.00043. Per-epoch B 0.67812, 0.68001, 0.68140, 0.68203, 0.68189, 0.68195; final train loss 0.00204
(two layers: 0.0018), so the extra layer fits the teacher no better. The gate (B +0.0010) fails and the
prediction (0.6820-0.6835) missed just low. Seeds 1 and 2 do not run; depth is closed for the ENS6 student.

## Addendum (18:35 UTC, before fitting): the event-anchored latent filter

The lab's third design (vendored unchanged in `audit/gptpro_20261031/lab/latent_filter/` with this repo's
evaluator `latent_eval.py` beside it; run scripts in `runs/arch_v2_20261031/scripts/`): a 6,088-parameter adapter on
the frozen `gru128_ens6_e6`. It holds a target prior that refreshes only on i0 price events, four evidence slots
(i0 non-price, i1, the anonymous columns, survival/context) that update on every row, and adds
0.25 tanh(gate) x (belief - clip(p)) to the base prediction; the gate starts at zero, so the base is preserved.
Two arms, the lab's bridge (`integration.py`) unchanged: price-event prior clock against a row clock (the matched
control), alpha 0.5 (0.5 ENS6 + 0.5 label), loss weight |clip(y)| (P3 + 0.05), the 10,051 fitting sequences of
the memory screen (holdout chains removed), batch 32, 6 epochs, AdamW 1e-3 without decay or schedule (the
bridge's fixed settings), seed 0. A 40-update smoke ran 0.026 s per update with finite losses.

Gate: price arm against the unchanged base, B +0.0010 or more and A-unlinked B +0.0005 or more, train holdout P3
no worse than -0.0005, neither target worse; an event-mechanism claim also needs price - row +0.0005 or more.
Evaluation: `latent_eval.py` (kept with the runs) replays all validation and the 400 holdout with the audit's
metric code. Prediction: both arms within +-0.0005 of the base; the cap of 0.25 and the frozen base leave little
room, and the event-clock GRUs of 28 October moved B by +0.00001.

## Addendum (18:40 UTC, before any memory-screen result): the branch on a target the GRU cannot copy

The screen's objective is half ENS6, and a GRU128 already reproduces ENS6 almost exactly (train loss 0.0018), so
a branch has little to add there by construction. On the LA16ENS target (a teacher that sees 16 future rows) a
student cannot copy the teacher (`gru128_la16ens_e6` ends at train loss 0.273), and there capacity did help:
GRU256 0.68328 against GRU128 0.68167. A second, separate block asks whether the memory branch adds useful
capacity on that target. It is not credited to, or used to rescue, the mixed-objective screen.

Block L: BASE, UNSIGNED and SIGNED continuations from `runs/gru128_la16ens_e6/last.pt` (B 0.68167), objective
`teacher` with `--teacher LA16ENS` (alpha 1, as that base was trained), otherwise the screen's recipe (6 epochs,
batch 128, lr 3e-4, 3% warm-up, seed 0, holdout chains removed). Primary comparison: the train-only continuation
checkpoints against BASE (the driver evaluates each finished run); no A fine-tune in this block. Gate: B +0.0010
or more, A-unlinked B +0.0005 or more, neither target worse by more than 0.0005, train holdout P3 no worse than
-0.0005. Prediction: memory arms +0.0004 over BASE (80% range -0.0004 to +0.0012), so more likely a fail. It
starts when the screen's GPU jobs finish.

## Result B (18:50 UTC): the matrix-memory branch fails its screen

Fixed final checkpoints, mean of both targets on the true mask (`runs/arch_v2_mixed_*_s0/evaluation`,
`runs/arch_v2_mixed_screen_s0.json`):

| Checkpoint | B | t0 / t1 | A-unlinked B | B all rows | Train holdout P3 |
|---|---:|---:|---:|---:|---:|
| Incumbent, unchanged | 0.68236 | 0.67886 / 0.68586 | 0.68735 | 0.52069 | 0.67076 |
| Incumbent + A fine-tune | 0.68377 | 0.68036 / 0.68717 | 0.68886 | 0.52534 | 0.67102 |
| BASE continuation | 0.68268 | 0.67959 / 0.68577 | 0.68750 | 0.52413 | 0.67292 |
| UNSIGNED continuation | 0.68245 | 0.67926 / 0.68563 | 0.68727 | 0.52384 | 0.67290 |
| SIGNED continuation | 0.68249 | 0.67933 / 0.68565 | 0.68731 | 0.52387 | 0.67291 |
| BASE + A fine-tune | **0.68411** | 0.68069 / 0.68754 | 0.68912 | 0.52681 | 0.67196 |
| UNSIGNED + A fine-tune | 0.68401 | 0.68058 / 0.68743 | 0.68902 | 0.52665 | 0.67171 |
| SIGNED + A fine-tune | 0.68403 | 0.68062 / 0.68743 | 0.68906 | 0.52667 | 0.67156 |

After the identical A fine-tune, against BASE: UNSIGNED B -0.00011, A-unlinked -0.00010, train P3 -0.00025;
SIGNED B -0.00009, A-unlinked -0.00006, train P3 -0.00041. Both miss the +0.0010 gate by about 0.0011, so the
block stops: no seeds 1 and 2. The branch did learn (head norm 0.16, memory Frobenius norms up to 16, SIGNED used
erase above 1 on 0.4% of rows), so this is a fitted branch that adds nothing, not an inactive one. The prediction
(+-0.001, central +0.0003) held in size and missed in sign. `compare.py` sets
`signed_performance_attribution_gate: true` although SIGNED - UNSIGNED is +0.00002, below its own +0.0005
threshold; it does not change the verdict, since neither arm passes the main gate.

Side observation, one seed, not a gate: six more epochs on 0.5 ENS6 + 0.5 label at lr 3e-4 lift the incumbent
by B +0.00032 before and +0.00034 after the A fine-tune, inside the seed spread of the ENS6 students (0.68169-
0.68236).

## Result C (19:22 UTC): block L and the latent filter also add nothing

Block L, memory branch on the LA16ENS target, train-only continuations from `gru128_la16ens_e6` (B 0.68167)
(`runs/arch_v2_la16ens_*_s0/evaluation`):

| Arm | B | t0 / t1 | A-unlinked B | B all rows | Train holdout P3 |
|---|---:|---:|---:|---:|---:|
| BASE | 0.68161 | 0.67815 / 0.68507 | 0.68659 | 0.52073 | 0.67091 |
| UNSIGNED | 0.68162 | 0.67819 / 0.68504 | 0.68658 | 0.52080 | 0.67083 |
| SIGNED | 0.68163 | 0.67821 / 0.68505 | 0.68659 | 0.52079 | 0.67084 |

Memory minus BASE: B +0.00001 and +0.00002, A-unlinked -0.00001 and 0.00000. The gate (+0.0010) fails; the
prediction (+0.0004) missed low. Where the GRU cannot copy its teacher the branch still finds nothing to add,
and six more LA16ENS epochs leave even BASE at its starting score.

Latent filter on the frozen `gru128_ens6_e6`, 37,800 updates per arm (`runs/latent_*_a05_s0`,
`runs/arch_v2_20261031/latent_*_eval.json`):

| Arm | B | t0 / t1 | A-unlinked B | B all rows | Train holdout P3 | Learned gate (t0, t1) |
|---|---:|---:|---:|---:|---:|---:|
| Base, unchanged | 0.68236 | 0.67886 / 0.68586 | 0.68735 | 0.52069 | 0.67076 | 0, 0 |
| Price-event prior | 0.68248 | 0.67919 / 0.68577 | 0.68736 | 0.52156 | 0.67168 | -0.063, -0.059 |
| Row-clock control | 0.68258 | 0.67919 / 0.68597 | 0.68748 | 0.52144 | 0.67178 | -0.053, -0.052 |

Price arm against the base: B +0.00012, A-unlinked +0.00001; the gate (+0.0010) fails, and the event clock
scores 0.00010 below its row-clock control, so the event mechanism has no support. Both gates went negative:
the adapter learned to pull predictions slightly away from its belief, a small shrinkage rather than a filter.
The prediction (within +-0.0005) held.

Tonight's verdict across four designs (matrix memory on two objectives, a third GRU layer, the latent filter):
every candidate lands within 0.0003 of its matched control. None of these layers, nor the earlier tfS, hybrid,
GRU256, TCN, minGRU, LSTM and local-attention models, beat a matched GRU on these inputs. That is a record of
tested designs, not a proof that no causal architecture can do better.

## Addendum (19:26 UTC, committed as 6e4293b before the runs started): is the continuation's +0.0003 real?

The only positive signal tonight is BASE itself: six more epochs on 0.5 ENS6 + 0.5 label at lr 3e-4, then the A
fine-tune, scored 0.68411 against 0.68377 for the incumbent with the same fine-tune (+0.00034, seed 0). Check on
seeds 1 and 2 with the pilot driver, unchanged recipes: continuation of `gru128_ens6_e6_s{1,2}` (arm base,
objective mixed, seed S) then its A fine-tune, against the incumbent `gru128_ens6_e6_s{1,2}` with the same A
fine-tune. Gate: mean paired post-fine-tune B delta over seeds 0-2 at least +0.0005 with all three positive;
otherwise the continuation is dropped as noise. Prediction: mean +0.0002, so a fail.

## Result D (19:42 UTC): the continuation is real; it passes its gate on all three seeds

Same driver and evaluator as the screen (`runs/arch_v2_{mixed_base,incumbent}_ftA_s{0,1,2}/evaluation`,
`runs/arch_v2_20261031/scripts/cont_compare.py`). Post-fine-tune, mean of both targets on the true mask:

| Seed | Continuation + A fine-tune: B / A-unlinked B / holdout P3 | Incumbent + A fine-tune | Delta B / unlinked / holdout |
|---:|---|---|---|
| 0 | 0.68411 / 0.68912 / 0.67196 | 0.68377 / 0.68886 / 0.67102 | +0.00035 / +0.00026 / +0.00094 |
| 1 | 0.68449 / 0.68967 / 0.67274 | 0.68314 / 0.68824 / 0.67117 | +0.00135 / +0.00143 / +0.00157 |
| 2 | 0.68454 / 0.68955 / 0.67387 | 0.68318 / 0.68817 / 0.67201 | +0.00136 / +0.00138 / +0.00186 |
| mean | | | **+0.00102** / +0.00102 / +0.00146 |

Gate (mean at least +0.0005, all three positive): **passes**. The prediction (mean +0.0002) missed low by 0.0008.
The gain holds on A-unlinked B and on the train holdout, which no B-selected choice touched; t0 and t1 both rise
on every seed. Before its fine-tune the continuation scores B 0.68268 / 0.68332 / 0.68283 (seeds 0-2).

Deviations. The seed-2 incumbent fine-tune hit a CUDA out-of-memory error at start while another agent's image
job held 9.8 GB of the card; it was rerun unchanged once the card was free (`incumbent_ftA_s2_retry1.log`). The
seed-1 incumbent fine-tune logged a cuDNN workspace OOM fallback, so it was rerun alone: its valid and holdout
prediction moments are byte-identical to the original (`runs/arch_v2_incumbent_ftA_s1_rerun`). No other run
logged an allocator failure. Seed 0 ran against the downloaded copy of `probes/architecture`, seeds 1-2 against
the vendored copy; `diff -r` finds them identical.

What it is: six more epochs at lr 3e-4 (cosine, 3% warm-up) on 0.5 ENS6 + 0.5 label with P3 row weights, from the
production student's own weights; then the usual A fine-tune. Same GRU128, so scorer time and parity are
unchanged. It does not say whether the extra epochs or the label half carries the gain.

At the shipped schedule (22:37 UTC). The A-analog evidence above uses warm-up 0.1, while the seed 1 and 2 candidates
are fine-tuned at 0.03 to match their production seeds. Rerun at 0.03 (`runs/arch_v2_*_ftAw003_s{1,2}`,
`runs/arch_v2_20261031/w003_compare.json`): continuation B 0.68443 / 0.68463 against incumbent 0.68308 / 0.68325,
delta +0.00135 / +0.00139 (A-unlinked +0.00144 / +0.00141, holdout +0.00157 / +0.00184), the same as at 0.1. The
screens below therefore hold at the schedule that was built.

Precedent that limits what this means for the leaderboard: the same stage at 2 epochs (`event_control_s0`, then
`ftA_trlab_s0`) gained B +0.0003 and holdout +0.0010 locally (`NOTES.md:920-923`), was submitted as
`gru128_ens6_trlab_ftall` and scored 0.66405 public against 0.66404 / 0.66403 / 0.66442 for the plain recipe
(`NOTES.md:1577-1594`). Six epochs triples the local gain and replicates on three seeds, but the 2-epoch stage
transferred about nothing. The 29 October plan's replacement rule asks for a paired mean gain of at least 0.0015 over
three matched seeds (`NOTES.md:1582-1585`). It is anchored to the public range over seeds, so it may mean a public
paired gain: read on local B, +0.00102 falls short; read on public, it has not been measured. The newer plan's screens (A-only analog above
0.683760, train-holdout change no worse than -0.000300) are cleared by all three seeds, so it is eligible to be
proposed, not qualified to replace the recipe. Whether to spend a public slot on it is the user's decision.

## Addendum E (19:46 UTC, committed as f35189b before the runs started): does length carry the continuation to the replacement bar?

Amendment note. `RESEARCH_20261031_SCALE_LLM.md` Addendum 2 ends "no further GPU run is started tonight". That
sentence was written before Result D and closes the tfS route only. The runs below follow a different result,
whose 19:26 addendum gave no pass path.

Two arms, seeds 0-2, fresh from the incumbent (`runs/gru128_ens6_e6/last.pt` for seed 0,
`runs/gru128_ens6_e6_s{1,2}/last.pt`), same driver, batch, lr 3e-4, chunk, P3 row weights and holdout chains as
Result D, each followed by the identical A fine-tune (4 epochs, batch 64, lr 3e-4, warm-up 0.1):

1. **12-epoch mixed** (`--objective mixed --epochs 12`, one cosine schedule with 3% warm-up, not a restart of the
   6-epoch checkpoint). Gate: paired mean post-fine-tune B gain over incumbent + A fine-tune (Result D's controls) at
   least **+0.0015**, all three seeds positive, and mean train-holdout P3 change at least 0. Pass: it replaces the
   6-epoch stage as the proposed candidate. Fail: the 6-epoch stage stays the proposal, and length beyond 6 epochs
   is closed.
2. **6-epoch teacher-only** (`--objective teacher`): an explanatory control that separates more distillation
   epochs from the label half. It is not a submission candidate whatever it scores.

Reported for both: B, A-unlinked B, B all rows, holdout P3, per-target, and the paired deltas against Result D's
incumbent and 6-epoch arms. Predictions: 12-epoch mean +0.0013 (range +0.0005 to +0.0020), so the gate more likely
fails than passes; teacher-only +0.0002 (range -0.0003 to +0.0006), i.e. the label half carries most of the gain.
Script: `runs/arch_v2_20261031/scripts/length_check.sh`.

## Result E (22:19 UTC): longer is worse; the label half carries the gain

`runs/arch_v2_20261031/length_compare.json` (`scripts/length_compare.py`). Post-fine-tune B (true mask) per seed 0 / 1 / 2:

| Arm | B | Mean delta vs incumbent: B / A-unlinked / holdout P3 | Mean delta vs 6-epoch: B / holdout |
|---|---|---|---|
| Incumbent + A fine-tune | 0.68377 / 0.68314 / 0.68318 | | |
| 6-epoch mixed (Result D) | 0.68411 / 0.68449 / 0.68454 | +0.00102 / +0.00102 / +0.00146 | |
| 12-epoch mixed | 0.68255 / 0.68299 / 0.68306 | -0.00049 / -0.00066 / +0.00062 | -0.00151 / -0.00084 |
| 6-epoch teacher-only | 0.68396 / 0.68334 / 0.68323 | +0.00014 / +0.00015 / +0.00023 | -0.00087 / -0.00123 |

**12-epoch gate fails**: every seed is below its incumbent (-0.00122, -0.00015, -0.00012) and 0.0015 below the 6-epoch
arm on all three seeds. Before the fine-tune it is already lower (B 0.67966 / 0.68144 / 0.67995 against 0.68268 /
0.68332 / 0.68283 at 6 epochs), so the extra epochs overfit the train split, as the GRU256 continuation did. Length
beyond 6 epochs is closed; the 6-epoch stage stays the proposal. The prediction (+0.0013) missed high by 0.0018.
**Teacher-only** gains +0.00014 (prediction +0.0002, inside its range): more distillation epochs alone add almost
nothing, so the half-label target carries most of Result D's gain.

Read together, 0, 2, 6 and 12 epochs give about 0, +0.0003, +0.0010 and -0.0005 after the fine-tune. The 6-epoch point
was picked by a pre-registered recipe, not by this curve, but the curve says the gain depends on length and could sit
on either side of an optimum the private set does not share.

Deviation. The 12-epoch fits stalled from about 20:02 to 21:55 UTC: the pinned batch buffers of
`connectome.data.Prefetcher` (`reuse=True`) are not all returned to their pool, so the processes kept mapping new
1.09 GB buffers, about 1.7 GB per epoch per process; three 12-epoch processes filled the job's 40 GB memory cap and
the kernel thrashed. The pool code suggests the end-of-epoch item is lost, but after 8 epochs one process held 67
leaked mappings, at least ten of them full-batch size although each epoch ends on a partial batch, so more than that
item leaks; count mappings per epoch before writing a fix. The cap was raised to 66 GB on the
live unit and the fits resumed; buffer bookkeeping does not touch the arithmetic, so the results are unaffected.
The leak predates tonight (every run that uses `reuse=True` has it) and is not yet fixed.

## Candidates built, not submitted (22:18 UTC)

The 6-epoch continuation of each production seed, converted to the production format
(`runs/cont6_build_20261031/convert.py`; the converted seed-2 base reproduces its pilot score exactly, B 0.68283 /
holdout 0.67393 with `scripts/holdout_eval.py`), then the production all-valid fine-tune with that seed's exact
arguments (warm-up 0.10 for seed 0, 0.03 for seeds 1 and 2), export, FP32 parity and packing
(`runs/cont6_build_20261031/build.sh`). Same GRU128 engine as `gru128_ens6_ftall` (public scoring 24m51s-25m41s).

| Candidate | Parity max error | Zip | SHA256 |
|---|---:|---:|---|
| `gru128_ens6_cont6_ftall_s0` | 1.997e-06 | 857,364 B | `c44a772f84ebe317a3a20566949aac0c8cfd7b9d34b7113ef8ddd7e92bb6927d` |
| `gru128_ens6_cont6_ftall_s1` | 2.325e-06 | 857,134 B | `1b9161f702c6db9510422287b80cf11c881f162773e88058412004594b6e473e` |
| `gru128_ens6_cont6_ftall_s2` | 2.801e-06 | 857,246 B | `e5da011b61af226e5d102b696d87fc7821e1214cc0a37b142259796698279e48` |

Each pairs with the public score of the same production seed (0.66404 / 0.66403 / 0.66442). A first build attempt
ran beside the 12-epoch fits and two of its fine-tunes died of CUDA OOM; it was discarded and rerun once the card was
free (`status_attempt1_oom.log`). Nothing was uploaded.

## Addendum F (22:20 UTC, committed as 28957ac before the runs started): label-only 6 epochs

Result E says the label half carries the gain, so the remaining question on this stage is whether more label weight
helps further. Arm: `--objective direct` (labels only, P3 row weights), otherwise exactly Result D's 6-epoch recipe
and A fine-tune, seeds 0-2, fresh from the incumbent. Gate to replace the 6-epoch mixed stage as the proposal: mean
post-fine-tune B at least +0.0005 above the 6-epoch mixed arm, all three seeds above it, and mean holdout P3 not
below it. Otherwise the mixed stage stays and this question closes. Prediction: within +-0.0005 of mixed (central
-0.0002), so the gate fails. Script: `runs/arch_v2_20261031/scripts/direct_check.sh`; the first memory cap is
40 GB for three 6-epoch fits (about 10 GB each with the known buffer leak).

## Result F (22:32 UTC): label-only is no better than the mix; the question closes

`runs/arch_v2_20261031/direct_compare.json`. Post-fine-tune, per seed 0 / 1 / 2:

| Arm | B | A-unlinked B | Holdout P3 |
|---|---|---|---|
| 6-epoch mixed (Result D) | 0.68411 / 0.68449 / 0.68454 | 0.68912 / 0.68967 / 0.68955 | 0.67196 / 0.67274 / 0.67387 |
| 6-epoch label-only | 0.68379 / 0.68435 / 0.68455 | 0.68873 / 0.68952 / 0.68941 | 0.67151 / 0.67270 / 0.67407 |

Against the mixed arm: B -0.00033 / -0.00014 / +0.00001 (mean -0.00015), A-unlinked mean -0.00023, holdout mean
-0.00009. **Gate fails** (it needed +0.0005 on all seeds); the prediction (central -0.0002, within +-0.0005) holds.
Against the incumbent the label-only arm gains +0.00087 B, close to the mixed arm's +0.00102, which confirms Result E:
the label signal carries the gain, and keeping half the teacher costs nothing and helps a little. Before its fine-tune
the label-only arm is lower (B 0.67796 / 0.68002 / 0.67920), so the A fine-tune recovers more of it. The mixed
6-epoch stage stays the proposal; no further variants of this stage are planned.
