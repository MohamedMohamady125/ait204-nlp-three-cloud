"""Load the SMS Spam Collection into Supabase (nlp.documents).

Dataset: ucirvine/sms_spam via Hugging Face datasets (5,574 messages,
label 0 = ham, 1 = spam). Cleaning: strip whitespace, drop empty rows
and exact duplicate texts. Split: seeded random 70/15/15
train/validation/test. Idempotent: clears the table first.

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python db/load.py
"""

from __future__ import annotations

import os
import random
import sys

from datasets import load_dataset
from supabase import create_client

SEED = 42
BATCH = 500


def main() -> None:
    ds = load_dataset("ucirvine/sms_spam", split="train")
    seen: set[str] = set()
    rows = []
    for item in ds:
        text = item["sms"].strip()
        if not text or text in seen:
            continue
        seen.add(text)
        rows.append({"text": text,
                     "label_or_summary": "spam" if item["label"] else "ham"})

    random.Random(SEED).shuffle(rows)
    n = len(rows)
    train_end, val_end = int(n * 0.7), int(n * 0.85)
    for i, row in enumerate(rows):
        row["split"] = ("train" if i < train_end
                        else "validation" if i < val_end else "test")
    spam = sum(1 for r in rows if r["label_or_summary"] == "spam")
    print(f"{n} unique messages ({spam} spam) -> "
          f"train {train_end}, val {val_end - train_end}, "
          f"test {n - val_end}")

    client = create_client(os.environ["SUPABASE_URL"],
                           os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    nlp = client.schema("nlp")
    nlp.table("documents").delete().gt("id", -1).execute()
    for i in range(0, n, BATCH):
        nlp.table("documents").insert(rows[i:i + BATCH]).execute()
        print(f"  inserted {min(i + BATCH, n)}/{n}", flush=True)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
