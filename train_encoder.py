# -*- coding: utf-8 -*-
"""Full fine-tune BERT / ERNIE for sentence-level scoring (K classes)."""
import argparse
import collections
import json
import os
import sys

import pandas as pd
import torch
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import compute_metrics, summarize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def focal_loss(logits, labels, alpha=None, gamma=2.0):
    """alpha-weighted focal loss; alpha is a per-class weight vector."""
    logp = nn.functional.log_softmax(logits.float(), dim=-1)
    p = logp.exp()
    logpt = logp.gather(1, labels.unsqueeze(1)).squeeze(1)
    pt = p.gather(1, labels.unsqueeze(1)).squeeze(1)
    at = 1.0 if alpha is None else alpha.to(logits.device).gather(0, labels)
    return (-at * (1.0 - pt).pow(gamma) * logpt).mean()


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, loss_type="ce", focal_gamma=2.0, **kw):
        super().__init__(**kw)
        self.class_weights = class_weights
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = None if self.class_weights is None else self.class_weights.to(outputs.logits.device)
        if self.loss_type == "focal":
            loss = focal_loss(outputs.logits, labels, alpha=w, gamma=self.focal_gamma)
        else:
            loss = nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


class DS(torch.utils.data.Dataset):
    def __init__(self, df, tok, max_len=256, ctx=False):
        self.df = df.reset_index(drop=True)
        self.tok, self.max_len, self.ctx = tok, max_len, ctx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        text = r["text"] if not self.ctx or not str(r.get("prev", "")).strip() \
            else str(r["prev"]).strip() + "\n" + r["text"]
        enc = self.tok(text, truncation=True, max_length=self.max_len)
        enc["labels"] = int(r["score"])
        return enc


def evaluate(model, tok, df, max_len, ctx, num_labels, batch=64):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(df), batch):
            sub = df.iloc[i:i + batch]
            texts = [(str(r["prev"]).strip() + "\n" + r["text"])
                     if ctx and str(r["prev"]).strip() else r["text"] for _, r in sub.iterrows()]
            enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            enc = {k: v.to(model.device) for k, v in enc.items()}
            preds.extend(torch.argmax(model(**enc).logits, -1).cpu().tolist())
    y = df["score"].astype(int).tolist()
    return summarize(y, preds, num_labels), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_dir", default=DATA)
    ap.add_argument("--num_labels", type=int, default=3)
    ap.add_argument("--name", default="encoder")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--ctx", action="store_true", help="prepend previous sentence")
    ap.add_argument("--max_steps", type=int, default=-1, help="smoke-test override")
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--class_weights", choices=["balanced", "none", "manual"], default="balanced")
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    k = args.num_labels

    out = os.path.join(ROOT, "outputs", args.name)
    os.makedirs(out, exist_ok=True)

    train = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    val = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    test = pd.read_csv(os.path.join(args.data_dir, "test.csv"))

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, num_labels=k, torch_dtype=torch.bfloat16)
    model.config.use_cache = False

    cnt = collections.Counter(train["score"].astype(int))
    if args.class_weights == "balanced":
        w = torch.tensor([len(train) / (float(k) * cnt[i]) for i in range(k)], dtype=torch.float32)
    elif args.class_weights == "manual":
        # class 0 weight = 1, class i weight = count_0 / count_i
        w = torch.tensor([1.0] + [cnt[0] / cnt[i] for i in range(1, k)], dtype=torch.float32)
    else:
        w = None
    print("num_labels:", k, "| loss:", args.loss, "| gamma:", args.focal_gamma,
          "| class_weights:", None if w is None else [round(x, 4) for x in w.tolist()],
          "| counts:", dict(cnt), flush=True)

    targs = TrainingArguments(
        output_dir=os.path.join(out, "ckpt"),
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=64,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        bf16=True,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="no",
        seed=args.seed,
        report_to="none",
        dataloader_pin_memory=True,
    )

    trainer = WeightedTrainer(
        class_weights=w,
        loss_type=args.loss,
        focal_gamma=args.focal_gamma,
        model=model,
        args=targs,
        train_dataset=DS(train, tok, args.max_len, args.ctx),
        eval_dataset=DS(val, tok, args.max_len, args.ctx),
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    res, preds = evaluate(model, tok, test, args.max_len, args.ctx, k)
    print("TEST:", json.dumps(res, ensure_ascii=False), flush=True)
    test = test.copy()
    test["pred"] = preds
    test.to_csv(os.path.join(out, "test_pred.csv"), index=False, encoding="utf-8")
    with open(os.path.join(out, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    model.save_pretrained(os.path.join(out, "model"))
    tok.save_pretrained(os.path.join(out, "model"))


if __name__ == "__main__":
    main()
