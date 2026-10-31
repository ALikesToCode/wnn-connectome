# Is something wrong with our method? Audit of 2026-10-31

The question: other teams using similar techniques score higher, so is something in our method wrong? This
audit lists what was checked in this round, compares our setup with what top participants have said, and
separates what is closed from what is still untested.

## Answer

No pipeline bug was found. Our best public score, a single GRU128, is 0.66442. The best single model another
participant has reported scores 0.665 public (Kenny, #help, 15 October, trained on train plus part of
validation), a difference close to our public seed noise (0.0004). The 0.011 public gap to first place is
reachable with past data only, because another team reached it; none of the checks below found its source.

## Checks this round

| Check | Result | Verdict | Receipt |
|---|---|---|---|
| Bounding standardized inputs (asinh) | B -0.00031 against a matched control | closed | `RESEARCH_20261031_INPUT_SQUASH.md` |
| Training determinism | a fresh control reproduced `gru128_la16ens_e6` exactly after every epoch | differences at a fixed seed are real effects | same |
| P3 row weights against none (4 epochs, seed 0, same recipe) | B 0.67198 -> 0.67511; all validation rows 0.50814 -> 0.50847 | +0.003 B, neutral on unscored rows | `runs/gru128_diff`, `runs/gru128_rw1P3` logs |
| Error split (`gru128_ens6_e6` on B) | t0 - t1 holds 90.5% of the target variance and 86% of t0's error variance; corr(t0, t1) = -0.81 | the error is mostly about direction | `scripts/error_sum_diff.py`, `runs/method_audit_20261031/error_sum_diff.txt` |
| Lookahead ladder (B) | ENS6 0.68297; LA8 0.71541; LA16 0.74267; LA16ENS 0.74557; LA32 0.78146; LA64 0.83171 | most of the distance to 1 is future information | `scripts/lookahead_ladder.py`, `runs/method_audit_20261031/lookahead_ladder.txt` |
| Six more epochs of GRU256 | B 0.68328 -> 0.68071; train holdout 0.67061 -> 0.66489 | overfits; closed | `RESEARCH_20261031_SCALE_LLM.md`, Result 1 |
| tfS to its scheduled four epochs | B 0.67827 -> 0.68047 over epochs 3-4; train holdout P3 0.66991; B still rose in epoch 4 | below GRU256 (B 0.68328); gate fails; as a seventh ENS6 member it adds +0.00003, so a longer tfS is closed as a teacher route (Addendum 2) | `RESEARCH_20261031_SCALE_LLM.md`, Result 2 |
| Independence of validation halves | B is a seeded random half (`connectome/train.py:67`), so recordings split into linked sequences can sit in both halves; gates since 29 October include an unlinked-B guard | known; the leak in earlier A-fitted results was never measured in one place | `NOTES.md:1160`, `RESEARCH_20261029_PUBLIC_FOLLOWUP.md` |
| Public-score mapping | fitted on seven train-only submissions (r = 0.957); first place maps to about B 0.692 | an extrapolation from train-only points | `NOTES.md:1164` |

The P3 weighting leaves the correlation on all rows unchanged, so if the private set scores rows by a
different criterion, as the first-place participant claims, the weighting is not a liability.

The ladder answers a different question from the leaderboard gap. It shows why no causal model approaches 1:
the targets depend on the next few hundred rows. It says nothing against closing the 0.009 B gap to first
place, which is causal by construction.

## What top participants say, against our record

From the read-only Discord notes (`runs/discord_recon_20261031/notes.md`):

| Statement | Our status | Evidence |
|---|---|---|
| G_alzi-Research (1st): deep learning, "never used their gru", no EMAs or hand-made features | the same approach: our own GRU, TCN and attention models on raw inputs and their differences; hand features stayed below the +0.002 gate | `TECHNICAL_REPORT.md` 5.2, 5.4 |
| G_alzi-Research: tuning a good architecture has the lowest return on compute | consistent: capacity and architecture closed, again this round | `TECHNICAL_REPORT.md` 5.2; `RESEARCH_20261031_SCALE_LLM.md` |
| G_alzi-Research: public and private use different `is_scored` criteria | unverified; P3 weighting is neutral on all rows | this audit |
| Quoted by G_alzi-Research: EMAs and financial features give about 0.67 public | our raw-input GRU reaches 0.664; features added less than +0.002 B | `NOTES.md` feature rounds |
| Kenny: single model 0.665 public, train plus part of validation | ours 0.66442 with an all-validation fine-tune | `NOTES.md` leaderboard |
| Order_of_the_Orb (3rd): "leaderboard data is data too" | 24 public submissions logged against pre-registered predictions; more probing risks fitting the public set | `NOTES.md` leaderboard |
| Gargantua (4th): an apparent merge of two top-30 entrants | untested; our models correlate 0.995-0.999 with each other, and a partner's model must correlate at most 0.982 to add +0.003 | `NOTES.md:1171` |
| Shrtcve: tick-scale imbalances could be reverse-engineered from the leaderboard data | a prohibited data exploit; not pursued | competition rules |

## Still open

1. **Team merge.** The only measured route to +0.003 or more, if a partner's model is independent enough.
   Deadline 2026-11-01 23:59 UTC; joins are final.
2. **Larger attention models.** tfS (11.6M parameters) finished below GRU256 and failed its gate (Result 2 in
   `RESEARCH_20261031_SCALE_LLM.md`), but tfM (about 53M), tfL (218.7M) and the Gemma 4 backbone never ran, and
   tfS was still rising slowly in its fourth epoch. The pre-registered "scale ruled out" verdict needs tfL, about
   4.2 hours per epoch on the local GPU.
3. **The exact target formula.** Known: targets change only on i0 price events, lie on a per-sequence
   lattice, and have a horizon fixed neither in rows nor in i0 events. The formula would show whether recent
   labels can be rebuilt at short delay; true labels 16 rows old are worth +0.131 as an oracle, and every
   reconstruction so far lost.
4. **The A-to-B leak through linked sequences** in results fitted on A before 29 October. Readout heads
   gained on B but transferred to the public score at about 0x; the leak is one candidate explanation.

Google Cloud still refuses GPU quota after the paid upgrade (`RESEARCH_20261031_CLOUD_MIGRATION.md`); work
continues on the local GPU.

## Addendum, 31 October evening

The outside audit's defects, architecture designs and the continuation that came out of them are in
`RESEARCH_20261031_AUDIT_CHECKS.md` and `RESEARCH_20261031_ARCH_MEMORY.md`; the state and open decisions are in
`HANDOFF_20261101.md`.
