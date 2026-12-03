"""Run rl.run_training.main with wandb.log also appended to $METRICS_JSONL."""
import json
import os

import torch

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import wandb  # noqa: E402

import rl.run_training as rt  # noqa: E402

_orig = wandb.log
out = os.environ["METRICS_JSONL"]


def log(d, step=None, **kw):
    rec = {"step": step}
    for k, v in d.items():
        try:
            rec[k] = float(v[0] if isinstance(v, (list, tuple)) else v)
        except Exception:
            pass
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return _orig(d, step=step, **kw)


rt.wandb.log = log
rt.main()
