"""Read per-step history from offline .wandb files (leveldb-log framing, protobuf records).

Usage (worktree root): uv run python read_wandb.py  -> writes rl_metrics.csv in this dir
"""

import glob
import json
import re
import struct

import pandas as pd
from wandb.proto import wandb_internal_pb2 as pb

BLOCK, HDR = 32768, 7
KEYS = ["eval/reward", "eval/sharpe_ratio", "train/alpha", "eval/annual_return", "eval/max_drawdown"]


def records(path):
    buf = open(path, "rb").read()
    assert buf[:4] == b":W&B"
    pos, parts = 7, b""
    while pos + HDR <= len(buf):
        left = BLOCK - pos % BLOCK
        if left < HDR:
            pos += left
            continue
        _crc, length, typ = struct.unpack("<IHB", buf[pos : pos + HDR])
        data = buf[pos + HDR : pos + HDR + length]
        pos += HDR + length
        if typ == 0 and length == 0:  # zero padding
            pos += BLOCK - pos % BLOCK if pos % BLOCK else 0
            continue
        if typ == 1:
            yield data
        elif typ == 2:
            parts = data
        elif typ == 3:
            parts += data
        elif typ == 4:
            yield parts + data


rows = []
for f in sorted(glob.glob("outputs/*/s*/wandb/offline-run-*/run-*.wandb")):
    tag, seed = re.search(r"outputs/([^/]+)/s(\d+)/", f).groups()
    for d in records(f):
        r = pb.Record()
        r.ParseFromString(d)
        if r.WhichOneof("record_type") != "history":
            continue
        h = {i.key or "/".join(i.nested_key): json.loads(i.value_json) for i in r.history.item}
        row = {"tag": tag, "seed": int(seed), "epoch": h.get("_step")}
        for k in KEYS:
            v = h.get(k)
            row[k] = v[0] if isinstance(v, list) else v
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv("docs/research/empirical/rl_metrics.csv", index=False)
print(df.to_string())
