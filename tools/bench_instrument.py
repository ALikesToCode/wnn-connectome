"""Bounded real-data training-step timing for the instrument-memory experiment, not CPU inference."""
import json
import time

import numpy as np
import torch
from connectome.data import ROOT, holdout_split
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, weighted_mse


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(.4)
    ck = torch.load(RUNS / "gru128_la16a1_e6/last.pt", weights_only=True, map_location="cpu")
    arrays = {k: np.load(ROOT / "train" / f"{k}.npy", mmap_mode="r") for k in ("X", "Y", "P3", "LA16")}
    ids = holdout_split(len(arrays["X"]), 400)[0][:128]
    x, y, p3, teacher = [torch.from_numpy(np.array(arrays[k][ids, :1000], dtype=np.float32)).cuda()
                        for k in ("X", "Y", "P3", "LA16")]
    configs = [("reference", ModelConfig()), *[(clock, ModelConfig(hidden=112, d_in=112,
                extra={"instrument_memory": 48, "instrument_clock": clock})) for clock in ("row", "event")]]
    report = []
    for name, cfg in configs:
        torch.manual_seed(0)
        model = SeqModel(cfg).cuda().train()
        model.feat_mean.copy_(ck["state_dict"]["feat_mean"])
        model.feat_std.copy_(ck["state_dict"]["feat_std"])
        opt = torch.optim.AdamW(model.parameters(), lr=.002, betas=(.9, .99))
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            pred, _ = model(x)
            loss = weighted_mse(pred[:, 99:], y[:, 99:], (p3[:, 99:] + .05)[..., None], teacher[:, 99:].clamp(-2, 2))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            torch.cuda.synchronize()
            if i:
                times.append(time.perf_counter() - start)
        report.append({"name": name, "parameters": sum(p.numel() for p in model.parameters()),
                       "median_step_seconds": float(np.median(times)),
                       "peak_chunk_gpu_bytes": torch.cuda.max_memory_allocated(),
                       "loss": float(loss.detach()), "finite_gradients": all(torch.isfinite(p.grad).all().item()
                                                                               for p in model.parameters())})
        print(json.dumps(report[-1]), flush=True)
        del model, opt, pred, loss, _
        torch.cuda.empty_cache()
    out = RUNS / "probes/instrument_step_v1.json"
    with out.open("x") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
