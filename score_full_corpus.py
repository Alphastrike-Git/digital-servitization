# -*- coding: utf-8 -*-
"""Score the full sentence corpus with a LoRA adapter; resumable, writes status."""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--max_len", type=int, default=256)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

os.makedirs(os.path.dirname(args.output), exist_ok=True)
status_path = args.output + ".status.json"

df = pd.read_parquet(args.input)
if args.limit:
    df = df.iloc[: args.limit].copy()
texts = df["text"].astype(str).tolist()
n = len(texts)
print("rows", n, flush=True)

tok = AutoTokenizer.from_pretrained(args.base)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
base = AutoModelForSequenceClassification.from_pretrained(
    args.base, num_labels=2, torch_dtype=torch.bfloat16, device_map={"": 0}
)
base.config.pad_token_id = tok.pad_token_id
model = PeftModel.from_pretrained(base, args.adapter)
model = model.merge_and_unload().eval()
model.config.pad_token_id = tok.pad_token_id
print("model merged", flush=True)

scores = np.full(n, np.nan, dtype=np.float32)
part = args.output + ".partial.npy"
if os.path.exists(part):
    old = np.load(part)
    if len(old) == n:
        scores = old
        print("resumed", int(np.isfinite(scores).sum()), flush=True)

t0 = time.time()
done = int(np.isfinite(scores).sum())
nb = (n + args.batch - 1) // args.batch
with torch.inference_mode():
    for bi, start in enumerate(range(0, n, args.batch)):
        idx = np.arange(start, min(start + args.batch, n))
        todo = idx[~np.isfinite(scores[idx])]
        if len(todo) == 0:
            continue
        enc = tok([texts[i] for i in todo], truncation=True, max_length=args.max_len,
                  padding=True, return_tensors="pt")
        enc = {k: v.to("cuda") for k, v in enc.items()}
        logits = model(**enc).logits
        scores[todo] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
        done += len(todo)
        if bi % 50 == 0 or done == n:
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (n - done) / max(rate, 1e-6) / 60
            np.save(part, scores)
            with open(status_path, "w", encoding="utf-8") as f:
                json.dump({"done": done, "total": n, "rate": round(rate, 1),
                           "eta_min": round(eta, 1), "state": "running",
                           "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
            print(f"{done}/{n} {rate:.1f}/s ETA {eta:.1f}min", flush=True)

out = df[["sent_id", "code", "year"]].copy()
out["p"] = scores
out.to_parquet(args.output, index=False)
with open(status_path, "w", encoding="utf-8") as f:
    json.dump({"done": n, "total": n, "state": "done",
               "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
print("DONE", args.output, flush=True)

# Acknowledgements:
# 感谢 DeepSeek 在数据分析、代码实现与论文修改过程中提供的协助。
# 感谢 Qwen（通义千问）提供 Qwen2.5-3B-Instruct 基础模型，小模型与开源生态为科研提供了重要支持。
# 感谢 Kimi 在文献梳理、思路讨论与论文修改过程中提供的协助。
