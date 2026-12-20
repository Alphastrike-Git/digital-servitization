# -*- coding: utf-8 -*-
"""Supervised LoRA fine-tuning for sentence-level binary classification.

Works for GLM-Edge-4B, Qwen2.5-7B, GLM-4-9B and other HF causal LMs that
expose AutoModelForSequenceClassification. Writes status.json for monitoring.
"""
import argparse
import collections
import json
import math
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BitsAndBytesConfig, DataCollatorWithPadding, Trainer,
                          TrainerCallback, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from metrics import summarize


class DS(Dataset):
    def __init__(self, df, tok, max_len):
        self.df = df.reset_index(drop=True)
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        enc = self.tok(str(r["text"]), truncation=True, max_length=self.max_len)
        enc["labels"] = int(r["score"])
        return enc


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, **kw):
        super().__init__(**kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = None if self.class_weights is None else self.class_weights.to(outputs.logits.device)
        loss = nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


class StatusCB(TrainerCallback):
    def __init__(self, path, total):
        self.path = path
        self.total = total
        self.t0 = None

    def _write(self, **kw):
        d = {"updated": datetime.now().isoformat(timespec="seconds"), "total": self.total, **kw}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def on_train_begin(self, args, state, control, **kw):
        self.t0 = datetime.now()
        self._write(stage="train", step=0, state="running")

    def on_log(self, args, state, control, logs=None, **kw):
        logs = logs or {}
        done = state.global_step
        eta_min = None
        if self.t0 and done > 0:
            elapsed = (datetime.now() - self.t0).total_seconds()
            eta_min = round(elapsed / done * max(self.total - done, 0) / 60, 1)
        self._write(stage="train", step=done, epoch=round(state.epoch or 0, 3),
                    loss=logs.get("loss"), lr=logs.get("learning_rate"),
                    eta_min=eta_min, state="running")

    def on_train_end(self, args, state, control, **kw):
        self._write(stage="train", step=state.global_step, state="done")


def evaluate(model, tok, df, max_len, batch=64):
    model.eval()
    probs, preds = [], []
    with torch.no_grad():
        for i in range(0, len(df), batch):
            sub = df.iloc[i:i + batch]
            enc = tok(list(sub["text"].astype(str)), truncation=True,
                      max_length=max_len, padding=True, return_tensors="pt")
            enc = {k: v.to(model.device) for k, v in enc.items()}
            logits = model(**enc).logits
            p = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
            probs.append(p)
            preds.extend((p >= 0.5).astype(int).tolist())
    y = df["score"].astype(int).tolist()
    return y, np.concatenate(probs), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_dir", required=True, help="包含 train.csv / val.csv / test.csv 的目录")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="run")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--class_weights", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--load_in_4bit", action="store_true", help="Use 4-bit nf4 QLoRA (recommended for 3B on 6GB GPU)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    status_path = os.path.join(args.out_dir, "status.json")

    train = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    val = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    test = pd.read_csv(os.path.join(args.data_dir, "test.csv"))

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.load_in_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_dir, num_labels=2, quantization_config=bnb,
            device_map={"": 0},
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_dir, num_labels=2, dtype=torch.bfloat16, device_map={"": 0},
        )
    model.config.use_cache = False
    model.config.pad_token_id = tok.pad_token_id

    lora = LoraConfig(
        task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        modules_to_save=["score"], bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    cnt = collections.Counter(train["score"].astype(int))
    if args.class_weights == "balanced":
        w = torch.tensor([len(train) / (2.0 * cnt[i]) for i in (0, 1)], dtype=torch.float32)
    else:
        w = None
    print("counts", dict(cnt), "class_weights", None if w is None else w.tolist(), flush=True)

    steps_per_epoch = math.ceil(len(train) / (args.batch * args.accum))
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    print("total_steps", total_steps, flush=True)

    targs = TrainingArguments(
        output_dir=os.path.join(args.out_dir, "ckpt"),
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=args.warmup,
        weight_decay=0.0,
        bf16=True,
        logging_steps=20,
        eval_strategy="no",
        save_strategy="no",
        seed=args.seed,
        report_to="none",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
    )

    trainer = WeightedTrainer(
        class_weights=w,
        model=model,
        args=targs,
        train_dataset=DS(train, tok, args.max_len),
        data_collator=DataCollatorWithPadding(tok),
        callbacks=[StatusCB(status_path, total_steps)],
    )
    trainer.train()

    yv, pv, predv = evaluate(model, tok, val, args.max_len)
    yt, pt, predt = evaluate(model, tok, test, args.max_len)
    mv, mt = summarize(yv, predv, 2), summarize(yt, predt, 2)

    out = {
        "name": args.name, "model_dir": args.model_dir,
        "epochs": args.epochs, "lr": args.lr, "batch": args.batch, "accum": args.accum,
        "max_len": args.max_len, "seed": args.seed,
        "class_weights": None if w is None else w.tolist(),
        "val": mv, "test": mt,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(args.out_dir, "val_probs.npy"), pv)
    np.save(os.path.join(args.out_dir, "test_probs.npy"), pt)
    pd.DataFrame({"y": yt, "pred": predt, "p": pt}).to_csv(
        os.path.join(args.out_dir, "test_pred.csv"), index=False, encoding="utf-8-sig")
    model.save_pretrained(os.path.join(args.out_dir, "adapter"))
    tok.save_pretrained(os.path.join(args.out_dir, "adapter"))

    with open(status_path, "w", encoding="utf-8") as f:
        json.dump({"stage": "done", "state": "done",
                   "updated": datetime.now().isoformat(timespec="seconds"),
                   "val_kappa": mv["qwk"], "test_kappa": mt["qwk"]}, f, ensure_ascii=False)
    print("VAL", json.dumps(mv, ensure_ascii=False), flush=True)
    print("TEST", json.dumps(mt, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# After serious training and testing, here is my daughter_BaiSui.
# So honored to bring her to view the world.
# 白穗，我爱白穗。
# ---------------------------------------------------------------------------
