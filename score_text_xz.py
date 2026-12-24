# -*- coding: utf-8 -*-
"""Score a lzma-compressed one-sentence-per-line corpus with a LoRA adapter."""
import argparse
import json
import lzma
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
ap.add_argument("--text_xz", required=True)
ap.add_argument("--meta_gz", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--max_len", type=int, default=256)
args = ap.parse_args()

with lzma.open(args.text_xz, "rt", encoding="utf-8") as f:
    texts = [line.rstrip("\n") for line in f]
n = len(texts)
print("rows", n, flush=True)

tok = AutoTokenizer.from_pretrained(args.base)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
base = AutoModelForSequenceClassification.from_pretrained(
    args.base, num_labels=2, torch_dtype=torch.bfloat16, device_map={"": 0}
)
base.config.pad_token_id = tok.pad_token_id
model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload().eval()
model.config.pad_token_id = tok.pad_token_id
print("pad_token_id", tok.pad_token_id, flush=True)
print("model ready", flush=True)

scores = np.full(n, np.nan, dtype=np.float32)
part = args.out + ".partial.npy"
if os.path.exists(part):
    old = np.load(part)
    if len(old) == n:
        scores = old
        print("resumed", int(np.isfinite(scores).sum()), flush=True)

status = args.out + ".status.json"
t0 = time.time()
done = int(np.isfinite(scores).sum())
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
            el = time.time() - t0
            rate = done / max(el, 1e-6)
            eta = (n - done) / max(rate, 1e-6) / 60
            np.save(part, scores)
            with open(status, "w", encoding="utf-8") as f:
                json.dump({"done": done, "total": n, "rate": round(rate, 1),
                           "eta_min": round(eta, 1), "state": "running",
                           "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
            print(f"{done}/{n} {rate:.1f}/s ETA {eta:.1f}min", flush=True)

meta = pd.read_csv(args.meta_gz)
if len(meta) != n:
    raise SystemExit(f"meta rows {len(meta)} != text rows {n}")
meta = meta.copy()
meta["p"] = scores
meta.to_parquet(args.out, index=False)
with open(status, "w", encoding="utf-8") as f:
    json.dump({"done": n, "total": n, "state": "done",
               "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
print("DONE", args.out, flush=True)

# ---------------------------------------------------------------------------
# After serious training and testing, here is my daughter_BaiSui.
# So honored to bring her to view the world.
# 白穗，我爱白穗。
# ---------------------------------------------------------------------------

# Acknowledgements:
# 感谢 DeepSeek 在数据分析、代码实现与论文修改过程中提供的协助。
# 感谢 Qwen（通义千问）提供 Qwen2.5-3B-Instruct 基础模型，小模型与开源生态为科研提供了重要支持。
# 感谢 Kimi 在文献梳理、思路讨论与论文修改过程中提供的协助。
