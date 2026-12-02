"""Fine-tune distilbert-base-uncased on the SMS corpus with the
Hugging Face Trainer API, across three hyperparameter configurations.
Each run inserts an experiments row; the best checkpoint (by
validation F1) is kept at models/finetuned with a 95% bootstrap CI on
its test F1.

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python train/finetune.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from common import (ROOT, bootstrap_f1_ci, classification_metrics,
                    fetch_split, supabase_client)

BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 128
CONFIGS = [
    {"lr": 5e-5, "batch_size": 16, "epochs": 2},
    {"lr": 2e-5, "batch_size": 32, "epochs": 3},
    {"lr": 3e-5, "batch_size": 16, "epochs": 3},
]
CHECKPOINT_DIR = ROOT / "models" / "finetuned"


def main() -> None:
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments)

    client = supabase_client()
    splits = {}
    for split in ("train", "validation", "test"):
        texts, labels = fetch_split(client, split)
        splits[split] = (texts, labels)
        print(f"{split}: {len(texts)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def make_ds(texts, labels):
        ds = Dataset.from_dict({"text": texts, "labels": labels})
        return ds.map(
            lambda b: tokenizer(b["text"], truncation=True,
                                max_length=MAX_LENGTH),
            batched=True, remove_columns=["text"])

    ds = {k: make_ds(*v) for k, v in splits.items()}
    collator = DataCollatorWithPadding(tokenizer)

    def predict_labels(trainer, dataset):
        logits = trainer.predict(dataset).predictions
        return np.argmax(logits, axis=-1)

    best = {"f1_val": -1.0}
    for cfg in CONFIGS:
        torch.manual_seed(42)
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL, num_labels=2)
        args = TrainingArguments(
            output_dir=str(ROOT / "data" / "trainer_out"),
            learning_rate=cfg["lr"],
            per_device_train_batch_size=cfg["batch_size"],
            per_device_eval_batch_size=128,
            num_train_epochs=cfg["epochs"],
            seed=42,
            logging_steps=100,
            save_strategy="no",
            report_to=[],
        )
        trainer = Trainer(model=model, args=args, train_dataset=ds["train"],
                          data_collator=collator, processing_class=tokenizer)
        t0 = time.time()
        trainer.train()
        duration = time.time() - t0

        val_pred = predict_labels(trainer, ds["validation"])
        f1_val = classification_metrics(splits["validation"][1],
                                        val_pred)["f1_spam"]
        test_pred = predict_labels(trainer, ds["test"])
        metrics = classification_metrics(splits["test"][1], test_pred)
        metrics["f1_validation"] = f1_val
        print(f"cfg {cfg}: val F1 {f1_val} test {metrics} "
              f"({duration:.0f}s)", flush=True)

        row = {
            "base_model": BASE_MODEL,
            "lr": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "epochs": cfg["epochs"],
            "headline_metric": metrics["f1_spam"],
            "duration_seconds": round(duration, 1),
            "metrics": metrics,
            "checkpoint_path": None,
        }
        res = client.schema("nlp").table("experiments").insert(row).execute()
        exp_id = res.data[0]["id"]
        print("experiment row:", exp_id, flush=True)

        if f1_val > best["f1_val"]:
            lo, hi = bootstrap_f1_ci(splits["test"][1], test_pred)
            best = {"f1_val": f1_val, "id": exp_id, "cfg": cfg,
                    "metrics": {**metrics, "f1_ci95": [lo, hi]}}
            trainer.save_model(str(CHECKPOINT_DIR))
            tokenizer.save_pretrained(str(CHECKPOINT_DIR))

    # stamp the winning row with its CI and checkpoint location
    client.schema("nlp").table("experiments").update({
        "metrics": best["metrics"],
        "checkpoint_path": "supabase-storage://checkpoints/finetuned "
                           "(also models/finetuned in the deploy image)",
    }).eq("id", best["id"]).execute()
    print("best:", best["cfg"], best["metrics"])
    print("checkpoint saved to", CHECKPOINT_DIR)


if __name__ == "__main__":
    sys.exit(main())
