"""Table of every run's per-epoch validation results."""
import json
from pathlib import Path

runs = Path(__file__).resolve().parents[1] / "runs"
for d in sorted(runs.iterdir()):
    f = d / "log.jsonl"
    if not f.exists() or not f.stat().st_size:
        continue
    meta = json.loads((d / "meta.json").read_text())
    recs = [json.loads(line) for line in f.read_text().splitlines()]
    print(f"{d.name}  ({meta['params']:,} params)")
    for r in recs:
        ema = f"  ema {r['ema_valid_wp']:.5f}" if "ema_valid_wp" in r else ""
        ema += f"  B {r['valid_B']:.5f}" if r.get("valid_B") else ""
        ema += f"  emaB {r['ema_valid_B']:.5f}" if r.get("ema_valid_B") else ""
        if "valid_wp" in r:
            print(f"  ep {r['epoch']}  valid {r['valid_wp']:.5f} (t0 {r['valid_t0']:.4f} t1 {r['valid_t1']:.4f})"
                  f"  all {r['valid_all']:.4f}  hold {r['hold_all']:.4f}{ema}  loss {r['train_loss']:.4f}  {r['secs']:.0f}s")
