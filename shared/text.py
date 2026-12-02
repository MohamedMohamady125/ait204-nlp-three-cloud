"""Shared text utilities: the request hash that keeps raw messages
out of the predictions table, and the label set."""

from __future__ import annotations

import hashlib

LABELS = ["ham", "spam"]          # index = model class id
MAX_CHARS = 1000                  # SMS are short; cap pathological input


def request_hash(text: str) -> str:
    """SHA-256 of the normalized input text. This is what gets
    persisted; the message itself never is."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
