# -*- coding: utf-8 -*-
"""LoRA fine-tune Qwen2.5-1.5B-Instruct as a K-class sentence scorer."""
import argparse
import collections
import json
import os
import sys

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import compute_metrics, summarize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "Qwen2.5-1.5B-Instruct")


def focal_loss(logits, labels, alpha=None, gamma=2.0):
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


def evaluate(model, tok, df, max_len, ctx, num_labels, batch=16):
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
    ap.add_argument("--data_dir", default=DATA)
    ap.add_argument("--model_dir", default=MODEL_DIR)
    ap.add_argument("--num_labels", type=int, default=3)
    ap.add_argument("--name", default="qwen_lora")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ctx", action="store_true")
    ap.add_argument("--max_steps", type=int, default=-1, help="smoke-test override")
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--class_weights", choices=["balanced", "none", "manual"], default="balanced")
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--grad_ckpt", choices=["on", "off"], default="on")
    ap.add_argument("--load_4bit", action="store_true", help="QLoRA 4-bit")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_targets", default="qkvo", choices=["qkvo", "all"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    k = args.num_labels

    out = os.path.join(ROOT, "outputs", args.name)
    os.makedirs(out, exist_ok=True)

    train = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    val = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    test = pd.read_csv(os.path.join(args.data_dir, "test.csv"))

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.load_4bit:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_dir, num_labels=k, quantization_config=bnb_cfg,
            device_map={"": 0})
        model.config.pad_token_id = tok.pad_token_id
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=(args.grad_ckpt == "on"))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_dir, num_labels=k, torch_dtype=torch.bfloat16)
        model.config.pad_token_id = tok.pad_token_id
        model.config.use_cache = False
        if args.grad_ckpt == "on":
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

    present = {n.split(".")[-1] for n, _ in model.named_modules()}
    candidates = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj", "gate_up_proj"]
    targets = candidates[:4] if args.lora_targets == "qkvo" else \
        [c for c in candidates if c in present]
    model = get_peft_model(model, LoraConfig(
        task_type="SEQ_CLS", r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.05, target_modules=targets,
        modules_to_save=["score"], bias="none"))
    print("lora_targets:", targets, "| r:", args.lora_r, "| alpha:", args.lora_alpha, flush=True)
    model.print_trainable_parameters()

    cnt = collections.Counter(train["score"].astype(int))
    if args.class_weights == "balanced":
        w = torch.tensor([len(train) / (float(k) * cnt[i]) for i in range(k)], dtype=torch.float32)
    elif args.class_weights == "manual":
        w = torch.tensor([1.0] + [cnt[0] / cnt[i] for i in range(1, k)], dtype=torch.float32)
    else:
        w = None
    print("num_labels:", k, "| loss:", args.loss, "| gamma:", args.focal_gamma,
          "| class_weights:", None if w is None else [round(x, 4) for x in w.tolist()],
          "| counts:", dict(cnt), flush=True)

    targs = TrainingArguments(
        output_dir=os.path.join(out, "ckpt"),
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=0.0,
        bf16=True,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="no",
        seed=args.seed,
        report_to="none",
        dataloader_pin_memory=True,
        gradient_checkpointing=(args.grad_ckpt == "on"),
        dataloader_num_workers=args.workers,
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
    print("peak_vram_GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)

    res, preds = evaluate(model, tok, test, args.max_len, args.ctx, k)
    print("TEST:", json.dumps(res, ensure_ascii=False), flush=True)
    test = test.copy()
    test["pred"] = preds
    test.to_csv(os.path.join(out, "test_pred.csv"), index=False, encoding="utf-8")
    with open(os.path.join(out, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    model.save_pretrained(os.path.join(out, "adapter"))
    tok.save_pretrained(os.path.join(out, "adapter"))


if __name__ == "__main__":
    main()

# Acknowledgements:
# 感谢 DeepSeek 在数据分析、代码实现与论文修改过程中提供的协助。
# 感谢 Qwen（通义千问）提供 Qwen2.5-3B-Instruct 基础模型，小模型与开源生态为科研提供了重要支持。
# 感谢 Kimi 在文献梳理、思路讨论与论文修改过程中提供的协助。
