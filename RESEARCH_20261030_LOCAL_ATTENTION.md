# Joint recurrent attention: fixed experiment

Test whether a jointly trained predictor can retrieve useful earlier recurrent
states that the current state alone loses. This is a new architecture screen,
not a rerun of the frozen rank-eight fast-memory adapter or the failed R16 pair.
The first-place objective remains unachieved. No submission is authorized by a
local screening result alone.

## Evidence and limits

[Attention-based Memory Selection Recurrent Network](https://arxiv.org/abs/1611.08656)
reports benefits from retrieving earlier recurrent states in language modeling.
[Transformer-XL](https://arxiv.org/abs/1901.02860) carries cached hidden activations
between training segments and stops their gradients across segment boundaries.
These support a mechanism, not a financial-score prediction or a reproduction.
[Frustratingly Short Attention Spans](https://arxiv.org/abs/1702.04521) finds that
attention often uses only a few recent states and that a simpler local model can
match it. [Do Transformers Need Deep Long-Range Memory?](https://aclanthology.org/2020.acl-main.672/)
finds that memory placement matters and every layer need not carry long memory.

The gateway's first broad query returned irrelevant cached competition material;
it was excluded. A focused primary-source search retrieved these papers. Full
Transformer-XL methodology and the latter paper's main text were available;
the other two retrievals exposed abstracts, not verified full methods. No
external code, weights or datasets enter this experiment.

Local counterevidence is substantial: frozen-state plus short-window direction
probes added little, and the earlier frozen-memory adapter harmed accuracy.
Joint representation learning is the distinction tested here. The chosen window
and dimensions are engineering choices fixed now, not measurements of an optimum.

## Architecture and matched controls

All three arms use the ordinary raw-plus-difference GRU128x2, projection128,
SiLU input and two-target linear head. Initialize all ordinary parameters and
fitting-only feature buffers identically for each seed. Train every parameter.

- BASE: unchanged ordinary predictor.
- INSTANT: add a current-state branch, V = SiLU(Wv h + bv), width32, then a
  bias-free 32-to-2 output added to the ordinary prediction.
- ATTENTION: the same value/output branch, but retrieve values using two heads
  of width16. Q and K are separate affine 128-to-32 projections. Attention logits
  are q dot k / sqrt(16) plus a learned bias per head and integer age0..127.
  Softmax covers the current state and at most127 previous states. Concatenate
  the heads and apply the output projection.

Q/K/V and output initial values match across added arms. Output weights and
relative-age biases start at zero; Q/K/V use the standard seeded linear-layer
initialization, seed20261030 plus the model seed, isolated from ordinary RNG.
All arms initially produce the same predictions. INSTANT retains unused Q/K
and age-bias tensors for state correspondence; it is a current-state capacity
control, not a claim of equal effective parameter count. No normalization,
dropout, added feature, extra label, positional input or auxiliary loss.

Cache projected keys and values, retain only127 prior rows, reset each sequence.
Training detaches all carried state at each1000-row TBPTT boundary, including
cached K/V. Within a chunk gradients flow through retrieved prior states.
At inference, query and cached states depend only on already consumed inputs.
No cache reset at attention implementation block boundaries. Stable softmax and
full warmup consumption are mandatory. No supervised adaptation at test time.

## Data and fixed fitting recipe

Reuse `runs/r12_input_pretraining/cohort.json`, SHA256
9303d3ac3c62535ced248ba07cb256e8302847d55b2e09166dbb534d2f78c7b7:
10051 fit,200 screen,200 reserved sequences. Known chains touching either
reference set or validation are excluded from fitting. Reuse the fitting-only
feature statistics from `runs/r12_input_pre_s0/initial.pt`; ordinary parameters
are freshly initialized with seed0 (then1/2 only after a screen pass).

Six epochs, batch128, chunk1000,9360 AdamW updates, lr0.002, decay0.0001,
betas(0.9,0.99), clip1, warmup0.03 then existing cosine schedule. Same sequence
permutations and exact supervised rows for all arms; ordinary FP32 training
with existing TF32 settings. Target is LA16 only, alpha1, weighted MSE with
absolute clipped true-label magnitude times(P3+0.05). No validation fitting,
online teacher, augmentation, checkpoint selection, sweep or early stopping.
Only final epoch6 is evaluated. Save and reload final checkpoints first.

LA16 is the existing validation-selected teacher; its original fitting chains
touch56 screen and48 reserved sequences. Report the teacher-unlinked subsets
(144/143 chains and152/150 chains) separately. These reused research cohorts
are not pristine private-period tests. All arms share this nuisance history.

## Correctness and resource gate before fitting

Tests must establish ordinary-model equivalence, identical initial predictions,
nonzero gradients after the zero output starts learning, finite trainability,
causal prefix invariance, arbitrary chunk/one-step agreement, correct oldest-row
eviction and sequence reset. Compare CPU NumPy/Numba streaming predictions with
FP32 PyTorch after nonzero synthetic output weights. Maximum error <=2e-5 on
two complete20000-row synthetic sequences; all outputs finite.

Benchmark fresh processes on one performance core with all numerical threads1,
CUDA hidden, three repeats of both ordinary and attention complete wrappers.
Use the same twenty supplied training sequences per repeat, warmup included.
Hash model/export/source bytes before timing. Record initialization, wall time,
RSS and per-row latency, including one empty-cache initialization trial.
Conservative projected scorer time = 2m52s plus (25m41s minus2m52s) times the
largest of the three paired attention/base latency ratios. Require <=55min,
plus10percent stress<60min, and RSS<12GiB. This permits using the full60-minute
allocation with margin and exclusive scoring; Intel-to-AMD calibration remains
an estimate. No public probe until trained parity and independent accuracy pass.

GPU work is serial, at most0.45 of the RTX5090, two compute threads, shared
blade-testlock, MemoryMax20G, MemorySwapMax2G and CPUQuota400percent. A synthetic
one-update feasibility run precedes fitting. Implementation/resource failures
must be recorded; they cannot be reported as accuracy results or rescued by
changing model dimensions, fitting budget or gates after outcomes are known.

## Accuracy and continuation rules

Seed0: evaluate200 screening sequences once, FP32, TF32 disabled. Save float64
per-sequence six-moment statistics for P3-weighted and all-row clipped global
weighted Pearson, rows99 onward, both targets separately and their average.
Use10000 shared whole-chain bootstrap draws, seed2026103017. Intervals condition
on the reused cohorts and model seeds, not the accumulated research selection.

ATTENTION must satisfy every condition versus BOTH BASE and INSTANT:

- mean P3 gain >=0.0005;
- each target's P3 gain >=0;
- all-row mean gain >=-0.0003;
- teacher-unlinked mean P3 gain >=0;
- every required prediction/statistic finite and nondegenerate.

Intervals are descriptive for this screen. Failure parks this exact architecture;
no window/head/learning-rate sweep, reserved data, B evaluation or upload follows.
Do not promote an INSTANT control by post-hoc selection.

Only a pass permits identical seeds1/2 for all arms and opening the200-sequence
reserved cohort once for all three seeds. Require paired mean P3 gain>=0.001
against both controls, each seed positive, both target mean gains nonnegative,
each all-row loss no worse than0.0003, nonnegative teacher-unlinked mean gain,
and a positive lower95percent shared-chain bound. No ensemble across seeds.

A confirmation pass requires a separately frozen production-transfer experiment
against the current ENS6 pipeline before any upload. A weaker LA16 baseline is
not sufficient competition eligibility. Failed gates remain failures; neither
successful execution nor a local gain completes the first-place objective.
