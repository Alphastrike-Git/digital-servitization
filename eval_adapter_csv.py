# -*- coding: utf-8 -*-
"""Evaluate a saved LoRA adapter on a labelled CSV (text, score)."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             precision_score, recall_score)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--max_len", type=int, default=256)
args = ap.parse_args()

df = pd.read_csv(args.csv)
texts = df["text"].astype(str).tolist()
y = df["score"].to_numpy().astype(int)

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

probs = []
with torch.inference_mode():
    for i in range(0, len(texts), args.batch):
        enc = tok(texts[i:i + args.batch], truncation=True, max_length=args.max_len,
                  padding=True, return_tensors="pt").to("cuda")
        logits = model(**enc).logits
        probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
p = np.concatenate(probs)
pred = (p >= 0.5).astype(int)
res = {
    "n": int(len(y)),
    "kappa": float(cohen_kappa_score(y, pred)),
    "acc": float(accuracy_score(y, pred)),
    "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    "precision_1": float(precision_score(y, pred, pos_label=1, zero_division=0)),
    "recall_1": float(recall_score(y, pred, pos_label=1, zero_division=0)),
    "tp": int(((pred == 1) & (y == 1)).sum()),
    "fp": int(((pred == 1) & (y == 0)).sum()),
    "fn": int(((pred == 0) & (y == 1)).sum()),
    "tn": int(((pred == 0) & (y == 0)).sum()),
}
print(json.dumps(res, ensure_ascii=False, indent=2))
