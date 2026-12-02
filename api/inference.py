"""Model serving: the fine-tuned checkpoint and the zero-shot
baseline, each loaded once on first use. CPU-only in production."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from shared.text import LABELS

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "models" / "finetuned"
ZERO_SHOT_MODEL = "typeform/distilbert-base-uncased-mnli"
MAX_LENGTH = 128


@lru_cache(maxsize=None)
def get_finetuned():
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT_DIR)
    model.eval()
    return tokenizer, model


@lru_cache(maxsize=None)
def get_zero_shot():
    from transformers import pipeline
    return pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)


@torch.no_grad()
def predict_finetuned(text: str) -> tuple[str, float]:
    """Returns (label, confidence)."""
    tokenizer, model = get_finetuned()
    inputs = tokenizer(text, truncation=True, max_length=MAX_LENGTH,
                       return_tensors="pt")
    probs = torch.softmax(model(**inputs).logits[0], dim=-1)
    idx = int(probs.argmax())
    return LABELS[idx], round(float(probs[idx]), 4)


def predict_zero_shot(text: str) -> tuple[str, float]:
    out = get_zero_shot()(text, candidate_labels=["spam", "ham"],
                          hypothesis_template="This text message is {}.")
    return out["labels"][0], round(float(out["scores"][0]), 4)
