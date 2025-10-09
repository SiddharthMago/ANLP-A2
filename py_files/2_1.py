# -----------------------------
# Imports
# -----------------------------
import os
import time
import json
import argparse
import numpy as np

import evaluate
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    set_seed,
)

# -----------------------------
# PARAMETERS (single place to edit)
# -----------------------------
DEFAULTS = dict(
    model_name="gpt2",       # GPT-2 small
    max_length=256,
    batch_size=8,
    num_epochs=3,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_steps=50,
    seed=42,
    output_dir="./finetuned",
    pad_to_multiple_of=8,    # set to None to disable; 8 works well on CUDA
    use_left_padding=True,   # GPT-style causal models benefit from left padding
    save_strategy="no",      # keep Trainer checkpoints off; we save via callback
    save_safetensors=True,
)

# -----------------------------
# Pretty stage printing helpers
# -----------------------------
def banner(msg: str):
    print("\n" + "=" * 80)
    print(msg)
    print("=" * 80 + "\n")

class EpochPrinter(TrainerCallback):
    """Logs epoch timings, runs eval, and saves only minimal artifacts:
       - finetuned/epoch-{n}/ (model + config + tokenizer + eval_metrics.json)
       - finetuned/best-model/ on accuracy improvement"""
    def __init__(self, num_epochs: int, eval_dataset, metric_name="accuracy", output_dir="./finetuned"):
        self.num_epochs = num_epochs
        self.eval_dataset = eval_dataset
        self.metric_name = metric_name
        self.output_dir = output_dir
        self.epoch_start_time = None
        self.total_start_time = None
        self.epoch = 0
        self.best_metric = -1.0

    def on_train_begin(self, args, state, control, **kwargs):
        self.total_start_time = time.time()
        banner("🚀 Training started")

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch += 1
        self.epoch_start_time = time.time()
        print(f"\n--- Epoch {self.epoch}/{self.num_epochs} started ---")

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        elapsed = time.time() - self.epoch_start_time
        print(f"--- Epoch {self.epoch}/{self.num_epochs} finished in {elapsed:.1f}s ---")

        # Run evaluation at the end of each epoch
        print("🔎 Running validation...")
        trainer = kwargs.get("trainer", None)
        if trainer is None:
            from inspect import getouterframes, currentframe
            for f in getouterframes(currentframe()):
                t = f.frame.f_locals.get("trainer")
                if t is not None:
                    trainer = t
                    break
        if trainer is None:
            print("⚠️ Could not access Trainer for validation/save in callback.")
            return

        val_metrics = trainer.evaluate(eval_dataset=self.eval_dataset)

        # accept both "accuracy" and "eval_accuracy"
        metric_val = val_metrics.get(self.metric_name) or val_metrics.get(f"eval_{self.metric_name}")
        if metric_val is None:
            print(f"⚠️ Metric '{self.metric_name}' not found in {list(val_metrics.keys())}")
            return

        metric_val = float(metric_val)
        print(f"✅ {self.metric_name}: {metric_val:.4f}")

        # 1) Save minimal per-epoch snapshot (model + config + tokenizer + metrics)
        epoch_dir = os.path.join(self.output_dir, f"epoch-{self.epoch}")
        os.makedirs(epoch_dir, exist_ok=True)
        print(f"💾 Saving epoch snapshot to: {epoch_dir}")
        trainer.save_model(epoch_dir)  # model + config
        if trainer.tokenizer is not None:
            trainer.tokenizer.save_pretrained(epoch_dir)
        with open(os.path.join(epoch_dir, "eval_metrics.json"), "w") as f:
            json.dump(val_metrics, f, indent=2)

        # 2) Save/refresh best-model on improvement
        if np.isfinite(metric_val) and metric_val > self.best_metric:
            self.best_metric = metric_val
            best_dir = os.path.join(self.output_dir, "best-model")
            os.makedirs(best_dir, exist_ok=True)
            print(f"🏆 New best {self.metric_name}={self.best_metric:.4f}. Saving to: {best_dir}")
            trainer.save_model(best_dir)
            if trainer.tokenizer is not None:
                trainer.tokenizer.save_pretrained(best_dir)

    def on_train_end(self, args, state, control, **kwargs):
        total_elapsed = time.time() - self.total_start_time
        banner(f"✅ Training complete in {total_elapsed/60:.2f} minutes")
        if self.best_metric >= 0:
            print(f"🏆 Best {self.metric_name}: {self.best_metric:.4f}")
        else:
            print("⚠️ No valid metric recorded during training.")

# -----------------------------
# Metrics (Evaluate)
# -----------------------------
accuracy = evaluate.load("accuracy")
precision = evaluate.load("precision")
recall = evaluate.load("recall")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy":          accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "precision_macro":   precision.compute(predictions=preds, references=labels, average="macro")["precision"],
        "recall_macro":      recall.compute(predictions=preds, references=labels, average="macro")["recall"],
        "f1_macro":          f1.compute(predictions=preds, references=labels, average="macro")["f1"],
    }

# -----------------------------
# Main
# -----------------------------
def main():
    # CLI overrides
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default=DEFAULTS["model_name"])
    p.add_argument("--max_length", type=int, default=DEFAULTS["max_length"])
    p.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--epochs", type=int, default=DEFAULTS["num_epochs"])
    p.add_argument("--learning_rate", type=float, default=DEFAULTS["learning_rate"])
    p.add_argument("--weight_decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--logging_steps", type=int, default=DEFAULTS["logging_steps"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--output_dir", type=str, default=DEFAULTS["output_dir"])
    p.add_argument("--pad_to_multiple_of", type=int, default=DEFAULTS["pad_to_multiple_of"])
    p.add_argument("--use_left_padding", action="store_true" if DEFAULTS["use_left_padding"] else "store_false")
    p.add_argument("--save_strategy", type=str, default=DEFAULTS["save_strategy"])
    p.add_argument("--save_safetensors", action="store_true" if DEFAULTS["save_safetensors"] else "store_false")
    args = p.parse_args()

    # Map back to variables
    MODEL_NAME = args.model_name
    MAX_LENGTH = args.max_length
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.epochs
    LR = args.learning_rate
    SEED = args.seed
    OUTPUT_DIR = args.output_dir
    PAD_TO_MULTIPLE_OF = args.pad_to_multiple_of
    USE_LEFT_PADDING = DEFAULTS["use_left_padding"]  # keep DEFAULT unless explicitly toggled above
    SAVE_STRATEGY = args.save_strategy
    SAVE_SAFETENSORS = DEFAULTS["save_safetensors"]

    set_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # -----------------------------
    # Load dataset
    # -----------------------------
    banner("📦 Loading AG News dataset")
    dataset = load_dataset("ag_news")
    print(dataset)

    # Split out 10% of train as validation
    banner("✂️  Creating train/validation split")
    dataset = dataset["train"].train_test_split(test_size=0.1, seed=SEED)
    train_ds = dataset["train"]
    eval_ds  = dataset["test"]
    test_ds  = load_dataset("ag_news")["test"]

    # -----------------------------
    # Tokenizer
    # -----------------------------
    banner("🔤 Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if USE_LEFT_PADDING:
        tokenizer.padding_side = "left"

    def preprocess(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,  # dynamic padding via DataCollator
        )

    banner("🧼 Tokenizing datasets (map + batched)")
    train_ds = train_ds.map(preprocess, batched=True, remove_columns=["text"])
    eval_ds  = eval_ds.map(preprocess,  batched=True, remove_columns=["text"])
    test_ds  = test_ds.map(preprocess,  batched=True, remove_columns=["text"])

    # Hugging Face expects "labels"
    train_ds = train_ds.rename_column("label", "labels")
    eval_ds  = eval_ds.rename_column("label", "labels")
    test_ds  = test_ds.rename_column("label", "labels")

    # -----------------------------
    # Data collator (dynamic padding)
    # -----------------------------
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=PAD_TO_MULTIPLE_OF if torch.cuda.is_available() else None
    )

    # -----------------------------
    # Model
    # -----------------------------
    banner("🧠 Loading GPT-2 with a classification head")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=4  # AG News has 4 classes
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    print("pad_token_id:", tokenizer.pad_token_id, "| model:", model.config.pad_token_id)

    model.to(device)

    # -----------------------------
    # TrainingArguments (no auto-checkpoints)
    # -----------------------------
    banner("⚙️  Setting up TrainingArguments")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=LR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        report_to="none",
        disable_tqdm=False,
        fp16=(device == "cuda"),
        save_strategy=SAVE_STRATEGY,       # ✅ turn off Trainer auto-checkpoints
        save_safetensors=SAVE_SAFETENSORS, # ✅ safer format for model weights
    )

    # -----------------------------
    # Trainer
    # -----------------------------
    banner("🧪 Initializing Trainer")
    epoch_cb = EpochPrinter(
        num_epochs=NUM_EPOCHS,
        eval_dataset=eval_ds,
        metric_name="accuracy",
        output_dir=OUTPUT_DIR,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=None,   # we'll evaluate manually at epoch end via callback
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[epoch_cb],
    )

    # -----------------------------
    # Train
    # -----------------------------
    banner("🏁 Starting training (watch the tqdm bar for live ETA)")
    _ = trainer.train()

    # -----------------------------
    # Evaluate (validation one more time)
    # -----------------------------
    banner("📊 Evaluating on validation split")
    val_metrics = trainer.evaluate(eval_dataset=eval_ds)
    for k, v in val_metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, (float, int)) else f"{k}: {v}")

    # -----------------------------
    # Final test evaluation + report
    # -----------------------------
    banner("🧾 Final evaluation on test set")
    test_preds = trainer.predict(test_ds)
    test_logits = test_preds.predictions
    test_labels = test_preds.label_ids
    test_y = np.argmax(test_logits, axis=-1)

    # Print standard metrics
    acc = accuracy.compute(predictions=test_y, references=test_labels)["accuracy"]
    prec = precision.compute(predictions=test_y, references=test_labels, average="macro")["precision"]
    rec = recall.compute(predictions=test_y, references=test_labels, average="macro")["recall"]
    f1_macro = f1.compute(predictions=test_y, references=test_labels, average="macro")["f1"]

    print(f"\nAccuracy: {acc:.4f}")
    print(f"Precision (macro): {prec:.4f}")
    print(f"Recall (macro): {rec:.4f}")
    print(f"F1 (macro): {f1_macro:.4f}\n")

    # Classification report and confusion matrix
    banner("🔎 Classification report")
    target_names = ["World", "Sports", "Business", "Sci/Tech"]
    print(classification_report(test_labels, test_y, target_names=target_names, digits=4))

    banner("🧩 Confusion matrix")
    cm = confusion_matrix(test_labels, test_y)
    print(cm)

    banner("💾 Done.")
    print("Saved minimal artifacts only: per-epoch folders and best-model.")

    # Save final test metrics to OUTPUT_DIR for easy grading
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "final_test_metrics.json"), "w") as f:
        json.dump(
            {
                "accuracy": float(acc),
                "precision_macro": float(prec),
                "recall_macro": float(rec),
                "f1_macro": float(f1_macro),
            }, f, indent=2
        )

if __name__ == "__main__":
    main()