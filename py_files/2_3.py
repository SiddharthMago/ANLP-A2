#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Q2.3 — 8‑bit / 4‑bit Loading with bitsandbytes (BNB) & Evaluation

This script loads your fine‑tuned checkpoint using **bitsandbytes** in either
8‑bit or 4‑bit and evaluates it. Useful for memory savings and measuring the
throughput/accuracy trade‑off versus FP32 and INT8 PTQ.

Usage
-----
# 8-bit load (default) on ag_news test
python q2_3_bnb_eval.py --finetuned_ckpt ./finetuned/best-model --load_in 8

# 4-bit load
python q2_3_bnb_eval.py --finetuned_ckpt ./finetuned/best-model --load_in 4

# other common flags
python q2_3_bnb_eval.py --dataset_name ag_news --split test --batch_size 16 --max_length 256

Requirements
------------
- bitsandbytes installed with CUDA support.
- accelerate for device mapping.
"""

import os
import json
import argparse
import numpy as np

import torch
from datasets import load_dataset
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

# -----------------------------
# PARAMETERS (overridable via CLI)
# -----------------------------
DEFAULTS = dict(
    finetuned_ckpt="./finetuned/best-model",
    load_in=8,  # 8 or 4
    dataset_name="ag_news",
    dataset_config=None,
    split="test",
    text_field="text",
    label_field="label",
    num_labels=4,
    max_length=256,
    batch_size=16,
    pad_to_multiple_of=None,
    padding_side="left",
    output_dir="./q2_3_out",
    seed=42,
    report_to="none",
)

# -----------------------------
# Metrics
# -----------------------------
accuracy = evaluate.load("accuracy")
precision = evaluate.load("precision")
recall = evaluate.load("recall")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "precision_macro": precision.compute(predictions=preds, references=labels, average="macro")["precision"],
        "recall_macro":    recall.compute(predictions=preds, references=labels, average="macro")["recall"],
        "f1_macro":        f1.compute(predictions=preds, references=labels, average="macro")["f1"],
    }

def build_tokenizer(args):
    tok = AutoTokenizer.from_pretrained(args.finetuned_ckpt, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = args.padding_side
    return tok

def load_data(args, tokenizer):
    ds = load_dataset(args.dataset_name, args.dataset_config) if args.dataset_config else load_dataset(args.dataset_name)
    test_ds = ds[args.split]

    def preprocess(batch):
        return tokenizer(
            batch[args.text_field],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )

    test_ds = test_ds.map(preprocess, batched=True, remove_columns=[args.text_field])
    if args.label_field != "labels":
        test_ds = test_ds.rename_column(args.label_field, "labels")
    return test_ds

def make_bnb_config(load_in: int) -> BitsAndBytesConfig:
    if load_in == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    elif load_in == 4:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        raise ValueError("load_in must be 8 or 4")

def eval_model(model, name, device, tokenizer, test_ds, args, data_collator):
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    targs = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "tmp_" + name.replace(" ", "_")),
        per_device_eval_batch_size=args.batch_size,
        report_to=args.report_to,
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        eval_dataset=test_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )

    print(f"\n==== Evaluating: {name} ====")
    metrics = trainer.evaluate()
    for k, v in metrics.items():
        if isinstance(v, (float, int)):
            print(f"{k}: {v:.4f}")
    return metrics

def main():
    p = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k, type=type(v) if v is not None else str, default=v)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not torch.cuda.is_available():
        print("⚠️ CUDA GPU not detected. bitsandbytes 8/4-bit loading may be unavailable or slow on CPU.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = build_tokenizer(args)
    test_ds = load_data(args, tokenizer)
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=args.pad_to_multiple_of if torch.cuda.is_available() else None
    )

    bnb_cfg = make_bnb_config(args.load_in)

    # Load the fine‑tuned model in 8-bit or 4-bit
    model = AutoModelForSequenceClassification.from_pretrained(
        args.finetuned_ckpt,
        quantization_config=bnb_cfg,
        device_map="auto",  # rely on accelerate for mapping
    )
    model.config.num_labels = args.num_labels
    model.config.pad_token_id = tokenizer.pad_token_id

    # Evaluate
    metrics = eval_model(
        model,
        name=f"BNB {args.load_in}-bit",
        device=device,
        tokenizer=tokenizer,
        test_ds=test_ds,
        args=args,
        data_collator=data_collator,
    )

    with open(os.path.join(args.output_dir, f"bnb_{args.load_in}bit_results.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved results to {os.path.join(args.output_dir, f'bnb_{args.load_in}bit_results.json')}")

if __name__ == "__main__":
    main()