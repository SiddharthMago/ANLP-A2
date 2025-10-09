import os
import json
import argparse
import numpy as np

import torch
import torch.nn as nn
from datasets import load_dataset
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

# -----------------------------
# PARAMETERS (overridable via CLI)
# -----------------------------
DEFAULTS = dict(
    finetuned_ckpt="./finetuned/best-model",
    dataset_name="ag_news",
    dataset_config=None,
    split="test",
    text_field="text",
    label_field="label",
    num_labels=4,
    max_length=256,
    batch_size=8,
    pad_to_multiple_of=None,
    padding_side="left",
    output_dir="./q2_2_out",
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

def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    # Quantize only Linear layers (safe + effective for transformer blocks & head)
    qmodel = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    return qmodel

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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = build_tokenizer(args)
    test_ds = load_data(args, tokenizer)
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=args.pad_to_multiple_of if torch.cuda.is_available() else None
    )

    # Load FP32 fine‑tuned model
    base_model = AutoModelForSequenceClassification.from_pretrained(args.finetuned_ckpt)
    base_model.config.pad_token_id = tokenizer.pad_token_id

    # Apply dynamic INT8 quantization (Linear-only)
    qmodel = quantize_dynamic_int8(base_model)

    # Evaluate FP32 (optional sanity)
    fp_metrics = eval_model(
        base_model,
        name="Fine-tuned FP32",
        device=device,
        tokenizer=tokenizer,
        test_ds=test_ds,
        args=args,
        data_collator=data_collator,
    )

    # Evaluate INT8
    int8_metrics = eval_model(
        qmodel,
        name="Post-Training Quantized INT8",
        device=device,
        tokenizer=tokenizer,
        test_ds=test_ds,
        args=args,
        data_collator=data_collator,
    )

    # Save comparison
    result = {
        "fp32_metrics": fp_metrics,
        "int8_metrics": int8_metrics,
    }
    with open(os.path.join(args.output_dir, "ptq_int8_results.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"Saved results to {os.path.join(args.output_dir, 'ptq_int8_results.json')}")

if __name__ == "__main__":
    main()