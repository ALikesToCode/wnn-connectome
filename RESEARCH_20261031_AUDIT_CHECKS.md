# The outside audit's defect claims, measured on our data (2026-10-31)

The 31 October outside audit (GPT Pro; package `Alpha_Connectome_Audit_Package.zip`, ledger of 48 records) found
its defects in source code and synthetic fixtures; it had no competition data. Its strategy report asks first
whether the three high-severity training defects touched real targets, and to skip the corrective retrains if
not. Measured here:

| Record | Claim | Measurement on our arrays | Verdict |
|---|---|---|---|
| F-21 | Residual targets clip(T) - clip(C) span +-4 but the consumer clips them to +-2 | For clip(LA16) - clip(ENS6): rows with \|r\| > 2 carry 0.39% of train metric weight (0.19% valid); the second clip removes 0.15% of the residual's weighted energy on train (0.07% valid). Sample of ~620 sequences per split, weight \|clip(y)\| (P3 + 0.05) | real in code, negligible in data; it cannot explain the failed residual runs |
| L-01 | ENS6 was selected with members clipped before blending, but written as a raw blend clipped afterwards | `audit_probes.ensemble_semantics` replayed the six members on B: the operators differ on 8.7e-6 of values; B 0.679351 / 0.686590 either way (difference 2.5e-7, chain interval [5.9e-8, 5.7e-7]); the stored cache equals the raw blend within fp16 rounding (max 0.00098). Blend beyond +-2: 7.8e-6 of train metric weight | real in code, no effect on ENS6 or its students |
| F-23 | Write-only TCN regeneration can use the causal default context instead of the saved lookahead | `audit_probes.tcn_cache_context` on 16 validation sequences: the stored `LA16` cache equals a replay with the checkpoint's saved context (lookahead 16) exactly (max error 0); the causal default would score 0.644 / 0.622 against 0.807 / 0.792 on those rows | did not occur for LA16 |

The remaining confirmed defects are in deployment tools (parity checks that pass NaN or exit 0 on failure, an
accuracy checker that skips a readout, partial argument reconstruction in `tools/ship.sh`) and in input
validation. None changes a recorded score: the incumbent has no readout, and its parity was checked at
submission. The audit's patch (`patches/confirmed_fixes.patch`) applies cleanly to this branch and keeps old
behaviour by default; it is not applied yet, because it touches 22 files and nothing measured here depends on it.

Also run: the train-only target-structure screen (`microstructure.target_structure`, 30 s, 40 held sequences).
None of its 50 fixed formula families (future endpoints, path extremes and first passage in row, i0-event,
joint-event and trade clocks) reconstructs the targets: best 3.11 lattice cells RMSE against 3.35 for a
current-price control, no exact matches. That finite family is closed.

Receipts (in `runs/audit_checks_20261031/`): `ensemble/result.json`, `tcn_context/result.json`,
`structure/result.json`, the phase logs, and `clip_incidence.py` (run as `.venv/bin/python -I clip_incidence.py data`).
