"""Zero-shot baseline: an off-the-shelf pretrained NLI classifier
(typeform/distilbert-base-uncased-mnli) asked whether each SMS is
spam, with no fine-tuning. Records the result as an experiments row
tagged base_model='zero_shot'.

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python train/baseline.py
"""

from __future__ import annotations

import sys
import time

from common import (bootstrap_f1_ci, classification_metrics, fetch_split,
                    supabase_client)

ZERO_SHOT_MODEL = "typeform/distilbert-base-uncased-mnli"


def main() -> None:
    from transformers import pipeline

    client = supabase_client()
    texts, labels = fetch_split(client, "test")
    print(f"test split: {len(texts)} messages", flush=True)

    clf = pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)
    t0 = time.time()
    preds = []
    for i in range(0, len(texts), 64):
        batch = texts[i:i + 64]
        out = clf(batch, candidate_labels=["spam", "ham"],
                  hypothesis_template="This text message is {}.")
        preds.extend(1 if o["labels"][0] == "spam" else 0 for o in out)
        print(f"  {min(i + 64, len(texts))}/{len(texts)}", flush=True)
    duration = time.time() - t0

    metrics = classification_metrics(labels, preds)
    lo, hi = bootstrap_f1_ci(labels, preds)
    metrics["f1_ci95"] = [lo, hi]
    print("zero-shot:", metrics, f"({duration:.0f}s)", flush=True)

    res = client.schema("nlp").table("experiments").insert({
        "base_model": "zero_shot",
        "headline_metric": metrics["f1_spam"],
        "duration_seconds": round(duration, 1),
        "metrics": {**metrics, "model": ZERO_SHOT_MODEL},
    }).execute()
    print("experiment row:", res.data[0]["id"])


if __name__ == "__main__":
    sys.exit(main())
