"""Supabase persistence for the API tier. Tables live in the `nlp`
schema; writes use the service-role key (RLS bypassed)."""

from __future__ import annotations

import os
from functools import lru_cache

from supabase import Client, create_client


@lru_cache(maxsize=1)
def client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    return create_client(url, key)


def nlp():
    return client().schema("nlp")


def project_ref() -> str:
    try:
        host = os.environ["SUPABASE_URL"].split("//", 1)[-1]
        return host.split(".")[0]
    except Exception:
        return "unknown"


def ping() -> bool:
    try:
        nlp().table("experiments").select("id").limit(1).execute()
        return True
    except Exception:
        return False


def serving_experiment_id() -> str | None:
    """The run whose checkpoint is actually deployed: the best-by-
    validation experiment, stamped with a checkpoint_path."""
    res = (nlp().table("experiments").select("id")
           .filter("checkpoint_path", "not.is", "null")
           .order("created_at", desc=True).limit(1).execute())
    return res.data[0]["id"] if res.data else None


def insert_prediction(request_hash: str, fine_tuned_output: str | None,
                      zero_shot_output: str | None, latency_ms: float,
                      experiment_id: str) -> dict:
    res = nlp().table("predictions").insert({
        "request_hash": request_hash,
        "fine_tuned_output": fine_tuned_output,
        "zero_shot_output": zero_shot_output,
        "latency_ms": round(latency_ms, 2),
        "served_by_experiment_id": experiment_id,
    }).execute()
    return res.data[0]


def leaderboard(limit: int = 20) -> list[dict]:
    res = (nlp().table("experiments")
           .select("id, base_model, lr, batch_size, epochs, "
                   "headline_metric, duration_seconds, metrics, "
                   "checkpoint_path, created_at")
           .order("headline_metric", desc=True).limit(limit).execute())
    return res.data


def metrics_summary() -> dict:
    preds = (nlp().table("predictions")
             .select("latency_ms, fine_tuned_output")
             .order("created_at", desc=True).limit(500).execute()).data
    latencies = sorted(p["latency_ms"] for p in preds) or [0]
    spam = sum(1 for p in preds if p["fine_tuned_output"] == "spam")
    return {
        "recent_predictions": len(preds),
        "spam_rate": round(spam / len(preds), 3) if preds else None,
        "latency_ms_avg": round(sum(latencies) / len(latencies), 2),
        "latency_ms_p50": latencies[len(latencies) // 2],
        "latency_ms_p95": latencies[int(len(latencies) * 0.95) - 1],
    }
