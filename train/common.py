"""Shared helpers for the training scripts: Supabase client, corpus
fetch, and metric computation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def supabase_client():
    from supabase import create_client
    return create_client(os.environ["SUPABASE_URL"],
                         os.environ["SUPABASE_SERVICE_ROLE_KEY"])


def fetch_split(client, split: str) -> tuple[list[str], list[int]]:
    """All documents of one split (paginated past the 1000-row cap)."""
    texts, labels = [], []
    page, start = 1000, 0
    while True:
        rows = (client.schema("nlp").table("documents")
                .select("text, label_or_summary").eq("split", split)
                .order("id").range(start, start + page - 1).execute()).data
        if not rows:
            break
        for r in rows:
            texts.append(r["text"])
            labels.append(1 if r["label_or_summary"] == "spam" else 0)
        start += page
    return texts, labels


def classification_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_spam": round(float(f1_score(y_true, y_pred, pos_label=1)), 4),
        "n_test": len(y_true),
    }


def bootstrap_f1_ci(y_true, y_pred, n_boot: int = 1000,
                    seed: int = 42) -> tuple[float, float]:
    """95% bootstrap confidence interval on spam-class F1."""
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(y_true[idx], y_pred[idx], pos_label=1))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)
