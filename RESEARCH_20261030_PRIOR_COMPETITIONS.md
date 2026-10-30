# Completed Wunder competitions: transferable evidence

Reviewed October 30, 2026. Scope: completed competitions and public author
write-ups. No current participant solution, external dataset or pretrained
weight was imported. Published architectures are hypotheses for local tests,
not evidence of a Connectome score gain.

## What is established

The [2025 official finals](https://wundernn.io/wunder_challenge/finals) list
insuperabilehart first (0.39638), stiv_yakovenko second (0.39579), denisalpino
seventh (0.39214), and 1rvinn twenty-second (0.38936). The task predicted the next
market state with mean R-squared on independent 1,000-row sequences, unlike
Connectome's future-price weighted correlation on 20,000-row sequences; see the
[historical challenge description](https://github.com/aicheye/wundernn/blob/best/CHALLENGE.md).

The runner-up reports using transformers and training on 4090/1080 GPUs, but
does not disclose a reproducible architecture, recipe or inference benchmark
([December 16 post](https://www.linkedin.com/posts/stepany_hft-timeseries-deeplearning-activity-7406669759808688128-z2Pn)).
The seventh-place author describes GALAM: relative-time attention, causal dual
decoders, slow fusion and Transformer/LSTM/TCN ideas. His sub-millisecond int8
claim lacks enough hardware and workload detail to transfer to our runtime
budget ([December 21 post](https://www.linkedin.com/posts/denisalpino_machinelearning-quantfinance-hft-activity-7408310006657519616-7_UT)).
Neither post establishes that a large attention model fits Connectome.

A [public GRU reconstruction](https://github.com/msrishav-28/wunder-fund-market-state-forecasting)
was published after the competition. Its
[technical report](https://github.com/msrishav-28/wunder-fund-market-state-forecasting/blob/main/reports/phase2_technical_report.md)
reports five GRUs at 0.3922 on development folds versus about 0.389 for one;
the untouched fifth fold scores 0.3498. Learned nonnegative weights slightly
trail equal averaging (0.3921 versus 0.3922), and two extra LSTMs add only
0.0003. These are local results, not a verified top leaderboard entry. Its
reported 4.17 ms per prediction would take about 45.6 hours on 39.4 million
rows at unchanged throughput.

The [22nd-place account's public experiment](https://github.com/1rvinn/wundernn/blob/main/competition_package/attention%20cosine%20head%202%2C3%20%2B%20stateful/solution.py)
recomputes a 100-row LSTM/attention window on each prediction. Its past-only
window can be causal even with bidirectional attention inside that window,
but the filename's stateful label does not mean cached recurrent execution.
Checkpoint-name inconsistencies prevent identifying it as the final entry.
Linked private/blocked notes were not accessed.

## Predictorium: stronger warnings about transfer and validation

The 2026 winner says adapting his previous winning architecture failed to beat
the new baseline; he then found a replacement, whose architecture remains
undisclosed ([March 6 post](https://www.linkedin.com/posts/insuperabilehart_the-second-competition-from-wunder-fund-has-activity-7435722017905123328-3oVk)).
The runner-up also declined to publish his solution
([author post](https://www.linkedin.com/posts/vostankovich_unfortunately-there-will-be-no-published-activity-7435710749680816128-89NU)).
There is no reproducible first-place recipe in these sources.

Correction to the earlier notes: Aayaann Kausar reports public third at one
point, fifth at the finish, then private twelfth. He retrospectively regrets
not training on train plus validation and not trying CCC. Those are untested
explanations, not private-test ablations
([April 1 post](https://www.linkedin.com/posts/aayaann-kausar-8b2813344_the-results-for-wunder-predictorium-challenge-activity-7445109885958021122-COOa)).
The organizer independently describes a nonstationary private-leaderboard
shake-up ([March 6 post](https://www.linkedin.com/posts/cheremovsky_the-wunder-predictorium-ended-a-activity-7435683676472041472-03p5)).

[londrwus/solution_wunderfund](https://github.com/londrwus/solution_wunderfund)
reports rank 43 and 0.2958 from four equally weighted members: GRU128,
combined-data LSTM128, train-only LSTM128 and the baseline. The author reports
0.2942 without the baseline, 0.2952 with an extra deep model, and 0.2887 when
replacing GRU128 with GRU256. Learned weights, stacking and smoothing improved
local validation but hurt the leaderboard. This supports testing diversity
and cost per gain, not automatically increasing width or member count.

The repository does not reproduce its README's claimed final ensemble.
[solution.py](https://github.com/londrwus/solution_wunderfund/blob/main/my_solution/solution.py)
lines 226-232 list five older models, while lines 314-360 and 419-488 show
one-thread ONNX, persistent recurrent state, normalized ensemble weights and
warmup batching. Normalization is fixed at load time; the advertised warmup
adaptation is absent. In
[train_gru.py](https://github.com/londrwus/solution_wunderfund/blob/main/training/train_gru.py),
noise, scale augmentation and MixUp exist, but the combined-data mode includes
validation in training and then uses that same validation set for selection.
Those local scores cannot qualify a new model trained on unseen labels.

A self-reported 74th-place entry says SWA helped slightly, without code or a
numeric ablation ([March 9 post](https://www.linkedin.com/posts/paranjay-sharma-87ps_machinelearning-hft-datascience-activity-7436787449210593281-RqhR)).
The [ten-model Predictorium portfolio](https://github.com/msrishav-28/wunder-fund-LOB-fairy-predictorium)
is explicitly a later reconstruction; 0.2846 is local validation, not a
competition score. Its estimator bootstrap does not establish a ceiling for
all causal models. Existing local augmentation and weight-averaging failures
remain failures; these accounts do not justify repeating the same sweeps.

## Concrete consequence for Connectome

Predictorium's roughly 1.5 million test rows allow about 2,400 microseconds per
row under a 60-minute cap. Connectome's 39.4 million allow only 91.4, about
26 times less. A 17-minute older entry would take about 447 minutes at unchanged
per-row cost. Warmup batching also covers about 9.9% of a 1,000-row sequence,
but only 0.495% of a 20,000-row sequence. Runtime-normalized comparisons matter.

The immediate test is a fixed equal mixture of two existing GRU128 models
trained against different teachers. This uses already-supported cached
recurrence and tests diversity without fitting blend weights on B. It is
specified in [the CPU-budget protocol](RESEARCH_20261030_CPU_BUDGET.md).
Three one-core timing repeats project 46.94 minutes conservatively, or 51.63
with a 10% allowance, using 1.23 GiB peak RSS. These are estimates calibrated
from actual single-model scoring times, not an official paired runtime.

Accuracy must be checked using A-only analogs; the production members have
seen all validation labels. The subsequent
[fixed A-only screen](RESEARCH_20261030_CPU_BUDGET_RESULTS.md) failed: the pair
trailed the stronger single and exceeded the allowed train-holdout loss.
No paired submission was made. A runtime pass alone cannot qualify a submission.
Attention and larger models remain possible research directions, but none of
these sources demonstrates the required marginal gain per CPU second here.
The first-place objective remains unachieved.
