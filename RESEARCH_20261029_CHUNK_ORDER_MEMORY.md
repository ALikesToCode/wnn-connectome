# Chunk-order resource amendment, October 29

The original synthetic pilot failed at its 0.30 CUDA allocation limit. Preserve
that failed result in runs/r15_chunk_order/bench.json and execution.jsonl. It did
not pass feasibility and did not authorize target fitting or reference evaluation.

All 1,486 tests passed at d68fe0a. The pilot completed one 80-update timing trial
each for BASE and REFRESH, but INTERLEAVE ran out of memory before its first
timed optimizer update. Its one-batch warmup completed. CUDA reported a 7.05 GiB
limit, a requested 376 MiB allocation, and 16.25 GiB still free on the device.
No real-data initializer, fit, reference score or validation score was produced.

The allocation limit was an operational precaution inherited from smaller
experiments. Four resident sequence batches need more memory; the failure does
not measure the statistical ordering hypothesis. Shared hardware was checked
again before this amendment; 23.7 of 24 GB VRAM was free. Keep the original failed
receipt and run one separately identified pilot with a 0.40 allocator allowance
(about 9.40 GiB on this device). This leaves most device memory available to other
work. Check free VRAM before execution and abort if the full allowance is unavailable.

Only the pilot/training GPU allowance changes. Model, pool4, batch128, complete
prefix, chunk1000, initialization, data, targets, update count, numerical settings,
runtime limits, accuracy thresholds and conditional confirmation rules remain
exactly those in RESEARCH_20261029_CHUNK_ORDER.md, whose SHA256 remains
1c3ea0eceab4fa9a192a13ade891d425f751c1bcec32cbcf909deec6412be3b4.
Final evaluation retains its existing 0.30 cap because it does not keep four
training batches resident. Host MemoryMax16G and MemorySwapMax2G remain unchanged.

The replacement pilot requires two complete 80-update timings per arm and all
the original finite-value, order, update-count, time and memory checks against
the new 0.40 allowance. It must pass before any real fit. Do not combine the old
partial timings with the replacement pilot or relabel the original as successful.
Preserve both receipts. No batch, pool, prefix, epoch or accuracy-gate change is
permitted by this amendment. No public submission is authorized by either pilot.

Bind this amendment's hash alongside the original protocol in every subsequent
initializer and result. New execution evidence belongs in
runs/r15_chunk_order/memory40/. The resource revision occurs before any real
training or reference outcome, so no observed target-score gain informed it.
