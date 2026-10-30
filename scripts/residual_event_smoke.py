"""Synthetic CUDA resource and serialization check; never opens competition data."""
from __future__ import annotations

import gc
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_info

from connectome.event_residual_heads import fit_base, fit_correction, predict_head
from connectome.event_residual_learning import fit_bundle, predict_bundle
from connectome.next_event_data import digest
from connectome.next_event_learning import permute_features


def main():
    out = Path('runs/residual_event_cuda_20261031.json')
    if out.exists():
        raise FileExistsError(out)
    started = time.monotonic()
    torch.set_num_threads(2)
    pools = threadpool_info()
    if any(pool['num_threads'] > 2 for pool in pools):
        raise RuntimeError('launch with two-thread BLAS/OpenMP environment limits')
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(731)
    n = 210432
    state = rng.normal(size=(n, 258)).astype(np.float32)
    target = -7 + 2 * state[:, 0]
    base = fit_base(state, target, device='cuda', epochs=1)
    design = np.column_stack((state, rng.normal(size=(n, 365)).astype(np.float32)))
    correction = fit_correction(design, target, np.full(n, -7.), base, device='cuda', epochs=1)
    assert np.isfinite(predict_head(correction, design[:100], device='cuda')).all()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    del state, design, target, base, correction
    gc.collect()
    torch.cuda.empty_cache()
    state = rng.normal(size=(72, 258)).astype(np.float32)
    features = rng.normal(size=(72, 365)).astype(np.float32)
    targets = np.column_stack((features[:, 0] > 0, features[:, 0], features[:, 1], features[:, 2]))
    sequence = np.repeat(np.arange(12), 6)
    fit_placebo, _ = permute_features(features, sequence, seed=20261031)
    eval_placebo, _ = permute_features(features, sequence, seed=20261032)
    bundle = fit_bundle(state, features, targets, sequence // 2, sequence, device='cuda',
                        epochs=1, batch_size=32, permuted_fit=fit_placebo, permuted_eval=eval_placebo)
    before = predict_bundle(bundle, state, features, sequence + 100, device='cuda')
    with tempfile.TemporaryDirectory(prefix='residual-cuda-', dir='runs') as temporary:
        path = Path(temporary) / 'fit.pt'
        torch.save(bundle, path)
        loaded = torch.load(path, map_location='cpu', weights_only=False)
        after = predict_bundle(loaded, state, features, sequence + 100, device='cuda')
        cpu = predict_bundle(loaded, state, features, sequence + 100, device='cpu')
    errors = {}
    for arm in before:
        np.testing.assert_array_equal(before[arm], after[arm])
        np.testing.assert_allclose(before[arm], cpu[arm], rtol=0, atol=2e-5)
        errors[arm] = float(np.max(np.abs(before[arm] - cpu[arm])))
    result = {'passed': True, 'synthetic_only': True, 'large_rows': n, 'state_width': 258,
              'correction_width': 623, 'peak_allocated_bytes': max(peak, torch.cuda.max_memory_allocated()),
              'peak_reserved_bytes': max(reserved, torch.cuda.max_memory_reserved()),
              'gpu_memory_fraction': .15, 'gpu': torch.cuda.get_device_name(0),
              'serialization_exact': True, 'cpu_gpu_max_abs': errors, 'thread_pools': pools,
              'elapsed_seconds': time.monotonic() - started,
              'sources': {str(path): digest(path) for path in
                          (Path(__file__), Path('connectome/event_residual_heads.py'),
                           Path('connectome/event_residual_learning.py'))}}
    with out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
