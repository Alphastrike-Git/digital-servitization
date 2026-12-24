# -*- coding: utf-8 -*-
"""Equal-weight GLM-1.5B + Qwen-3B ensemble scorer.

Usage:
  python -X utf8 scripts/score_ensemble.py --input corpus.csv --output scored.csv
  python -X utf8 scripts/score_ensemble.py --input corpus.xlsx --text_col 句子 --id_col 序号

Features: sequential model loading (6 GB safe), resumable checkpoints,
per-model probabilities, ensemble probability, 0.5 threshold, confidence.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BitsAndBytesConfig)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLM_BASE = os.path.join(ROOT, "baseline_models", "glm-edge-1.5b-chat")
GLM_ADAPTER = os.path.join(ROOT, "02_模型适配器", "glm_v3_ep1_adapter")
QWEN_BASE = os.path.join(ROOT, "baseline_models", "Qwen2.5-3B-Instruct")
QWEN_ADAPTER = os.path.join(ROOT, "02_模型适配器", "qwen3b_v3_adapter")


def read_input(path, text_col, id_col):
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    if text_col not in df.columns:
        raise SystemExit(f"text column '{text_col}' not found; columns={list(df.columns)}")
    texts = df[text_col].fillna("").astype(str).tolist()
    ids = df[id_col].astype(str).tolist() if id_col and id_col in df.columns else [str(i) for i in range(len(df))]
    return df, texts, ids


def load_state(ckpt_dir, n, name):
    path = os.path.join(ckpt_dir, f"prob_{name}.npy")
    if os.path.exists(path):
        arr = np.load(path)
        if len(arr) == n:
            return arr
    return np.full(n, np.nan, dtype=np.float32)


def save_state(ckpt_dir, arr, name):
    os.makedirs(ckpt_dir, exist_ok=True)
    tmp = os.path.join(ckpt_dir, f"prob_{name}.npy.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, os.path.join(ckpt_dir, f"prob_{name}.npy"))


def run_model(kind, base_dir, adapter, texts, out, ckpt_dir, name,
              max_len=256, batch=32, four_bit=False, log_every=20):
    todo = np.isnan(out)
    if not todo.any():
        print(f"{name}: all rows already scored", flush=True)
        return out
    tok = AutoTokenizer.from_pretrained(adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if four_bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        base = AutoModelForSequenceClassification.from_pretrained(
            base_dir, num_labels=2, quantization_config=bnb, device_map={"": 0})
    else:
        base = AutoModelForSequenceClassification.from_pretrained(
            base_dir, num_labels=2, torch_dtype=torch.bfloat16).cuda()
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, adapter).eval()

    idxs = np.flatnonzero(todo)
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for start in range(0, len(idxs), batch):
            sel = idxs[start:start + batch]
            enc = tok([texts[i] for i in sel], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt")
            enc = {k: v.cuda() for k, v in enc.items()}
            p = torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
            out[sel] = p
            done += len(sel)
            if done % (batch * log_every) < batch or start + batch >= len(idxs):
                save_state(ckpt_dir, out, name)
                rate = done / max(time.time() - t0, 1e-6)
                print(f"{name}: {done}/{len(idxs)} rows, {rate:.1f} rows/s, "
                      f"ETA {int((len(idxs)-done)/max(rate,1e-6))}s", flush=True)
    save_state(ckpt_dir, out, name)
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--id_col", default="id")
    ap.add_argument("--ckpt_dir", default=os.path.join(ROOT, "outputs", "score_ckpt"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch_glm", type=int, default=32)
    ap.add_argument("--batch_qwen", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--include_text", action="store_true")
    ap.add_argument("--prior_train", type=float, default=0.1184,
                    help="positive rate of training data for optional prior correction")
    ap.add_argument("--prior_target", type=float, default=0.0,
                    help="target positive rate; 0 disables prior correction")
    args = ap.parse_args()

    df, texts, ids = read_input(args.input, args.text_col, args.id_col)
    n = len(texts)
    print(f"input rows: {n}", flush=True)

    p_glm = load_state(args.ckpt_dir, n, "glm")
    p_glm = run_model("glm", GLM_BASE, GLM_ADAPTER, texts, p_glm, args.ckpt_dir,
                      "glm", args.max_len, args.batch_glm, False)
    p_qwen = load_state(args.ckpt_dir, n, "qwen")
    p_qwen = run_model("qwen", QWEN_BASE, QWEN_ADAPTER, texts, p_qwen, args.ckpt_dir,
                       "qwen", args.max_len, args.batch_qwen, True)

    p_ens = (p_glm + p_qwen) / 2.0
    if args.prior_target and 0 < args.prior_target < 1:
        def logit(p):
            p = np.clip(p, 1e-6, 1 - 1e-6)
            return np.log(p / (1 - p))
        shift = np.log(args.prior_target / (1 - args.prior_target)) - \
            np.log(args.prior_train / (1 - args.prior_train))
        p_ens = 1 / (1 + np.exp(-(logit(p_ens) + shift)))
    pred = (p_ens >= args.threshold).astype(int)
    conf = np.abs(p_ens - 0.5) * 2

    out = pd.DataFrame({
        "id": ids,
        "p_glm": np.round(p_glm, 6),
        "p_qwen": np.round(p_qwen, 6),
        "p_ens": np.round(p_ens, 6),
        "pred": pred,
        "confidence": np.round(conf, 4),
    })
    if args.include_text:
        out.insert(1, "text", texts)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"wrote {args.output}: {len(out)} rows", flush=True)


if __name__ == "__main__":
    main()
