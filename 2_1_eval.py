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
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

# -----------------------------
# PARAMETERS (single place to edit; all overridable via CLI)
# -----------------------------
DEFAULTS = dict(
    finetuned_ckpt="./finetuned/best-model",
    baseline_model="gpt2",
    dataset_name="ag_news",
    dataset_config=None,   # e.g., "default" if needed
    split="test",
    text_field="text",
    label_field="label",
    num_labels=4,
    max_length=256,
    batch_size=8,
    pad_to_multiple_of=None,    # e.g., 8 for CUDA-aligned padding
    padding_side="left",        # "left" | "right"
    tokenizer_source="finetuned",  # "finetuned" | "baseline" | "explicit"
    tokenizer_name=None,           # used when tokenizer_source="explicit"
    local_files_only_finetuned=True,
    baseline_random_head=True,  # if True: create a random classification head for baseline
    output_dir="./eval_results",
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
    if args.tokenizer_source == "finetuned":
        name = args.finetuned_ckpt
    elif args.tokenizer_source == "baseline":
        name = args.baseline_model
    else:
        name = args.tokenizer_name or args.finetuned_ckpt
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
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

def eval_model(model, name, device, tokenizer, test_ds, args, data_collator):
    model.to(device)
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
        arg = "--" + k
        if isinstance(v, bool):
            # boolean flags: --flag / --no-flag style is more elaborate; keep simple
            p.add_argument(arg, action="store_true" if v is False else "store_false")  # inverted semantics if True default
        else:
            p.add_argument(arg, type=type(v) if v is not None else str, default=v)
    args = p.parse_args()

    # Normalize booleans from simplistic parser above
    # If defaults[bool]==True and user passes flag -> becomes False (toggle). Same for False -> True.
    # For clarity, map them explicitly:
    args.local_files_only_finetuned = bool(DEFAULTS["local_files_only_finetuned"]) ^ bool(args.local_files_only_finetuned)
    args.baseline_random_head       = bool(DEFAULTS["baseline_random_head"]) ^ bool(args.baseline_random_head)

    os.makedirs(args.output_dir, exist_ok=True)
    rng_device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {rng_device}")

    # Tokenizer & data
    tokenizer = build_tokenizer(args)
    test_ds = load_data(args, tokenizer)
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=args.pad_to_multiple_of if torch.cuda.is_available() else None
    )

    # 1) Fine-tuned model
    finetuned = AutoModelForSequenceClassification.from_pretrained(
        args.finetuned_ckpt,
        local_files_only=args.local_files_only_finetuned
    )
    best_metrics = eval_model(
        finetuned,
        name="Fine-tuned",
        device=rng_device,
        tokenizer=tokenizer,
        test_ds=test_ds,
        args=args,
        data_collator=data_collator,
    )

    # 2) Baseline model
    if args.baseline_random_head:
        baseline = AutoModelForSequenceClassification.from_pretrained(args.baseline_model, num_labels=args.num_labels)
    else:
        baseline = AutoModelForSequenceClassification.from_pretrained(args.baseline_model)

    if getattr(baseline.config, "num_labels", None) != args.num_labels:
        baseline.config.num_labels = args.num_labels
    baseline.config.pad_token_id = tokenizer.pad_token_id

    base_metrics = eval_model(
        baseline,
        name=f"Baseline ({args.baseline_model})",
        device=rng_device,
        tokenizer=tokenizer,
        test_ds=test_ds,
        args=args,
        data_collator=data_collator,
    )

    # 3) Compare & save
    acc1 = best_metrics.get("eval_accuracy") or best_metrics.get("accuracy")
    acc0 = base_metrics.get("eval_accuracy") or base_metrics.get("accuracy")
    delta = (float(acc1) - float(acc0)) if (acc1 is not None and acc0 is not None) else None

    summary = {
        "finetuned_metrics": best_metrics,
        "baseline_metrics": base_metrics,
        "delta_accuracy": delta,
        "config": {
            "finetuned_ckpt": args.finetuned_ckpt,
            "baseline_model": args.baseline_model,
            "dataset_name": args.dataset_name,
            "dataset_config": args.dataset_config,
            "split": args.split,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "tokenizer_source": args.tokenizer_source,
            "padding_side": args.padding_side,
        },
    }
    with open(os.path.join(args.output_dir, "comparison_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if delta is not None:
        print(f"\nΔ Accuracy (fine-tuned - baseline): {delta:.4f}")
    print(f"Saved results to: {os.path.join(args.output_dir, 'comparison_results.json')}")

if __name__ == "__main__":
    main()