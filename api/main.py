"""FastAPI model tier: fine-tuned SMS spam classifier vs zero-shot
baseline, with an experiment leaderboard and an audit trail that
stores request hashes, never message text.

This service is the backend a classmate's FleetDeck dashboard reads:
endpoints are stable, documented at /docs, and CORS-open for GETs.
"""

from __future__ import annotations

import os
import subprocess
import time

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from api import db, inference
from shared.text import MAX_CHARS, request_hash

TAGS = [
    {"name": "inference", "description": "Classify an SMS with the "
     "fine-tuned model or the zero-shot baseline."},
    {"name": "data", "description": "Experiment leaderboard and service "
     "metrics from Supabase."},
    {"name": "ops", "description": "Health and build metadata."},
]

app = FastAPI(
    title="Three-Cloud SMS Spam Classifier API",
    description="Fine-tuned distilbert-base-uncased vs a zero-shot "
    "baseline, with every experiment recorded in Supabase.",
    version="1.0.0",
    openapi_tags=TAGS,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # FleetDeck dashboards read this API
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS,
                      description="The SMS message to classify.")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is empty or whitespace")
        return v


def _git_sha() -> str:
    sha = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_SHA")
    if sha:
        return sha
    try:
        return (subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode().strip())
    except Exception:
        return "unknown"


def _experiment_id() -> str:
    exp_id = db.serving_experiment_id()
    if exp_id is None:
        raise HTTPException(status_code=503,
                            detail="no experiment registered in Supabase")
    return exp_id


@app.post("/predict", tags=["inference"])
def predict(req: PredictRequest) -> dict:
    exp_id = _experiment_id()
    t0 = time.perf_counter()
    label, confidence = inference.predict_finetuned(req.text)
    latency_ms = (time.perf_counter() - t0) * 1000
    zs_label, _ = inference.predict_zero_shot(req.text)

    db.insert_prediction(request_hash(req.text), label, zs_label,
                         latency_ms, exp_id)
    return {
        "label": label,
        "confidence": confidence,
        "zero_shot_label": zs_label,
        "latency_ms": round(latency_ms, 2),
        "request_hash": request_hash(req.text),
        "served_by_experiment_id": exp_id,
        "model": "fine_tuned_distilbert",
    }


@app.post("/predict_zero_shot", tags=["inference"])
def predict_zero_shot(req: PredictRequest) -> dict:
    exp_id = _experiment_id()
    t0 = time.perf_counter()
    label, confidence = inference.predict_zero_shot(req.text)
    latency_ms = (time.perf_counter() - t0) * 1000

    db.insert_prediction(request_hash(req.text), None, label,
                         latency_ms, exp_id)
    return {
        "label": label,
        "confidence": confidence,
        "latency_ms": round(latency_ms, 2),
        "request_hash": request_hash(req.text),
        "model": "zero_shot_baseline",
    }


@app.get("/experiments", tags=["data"])
def experiments(limit: int = 20) -> list[dict]:
    return db.leaderboard(limit=min(limit, 100))


@app.get("/metrics", tags=["data"])
def metrics() -> dict:
    return db.metrics_summary()


@app.get("/healthz", tags=["ops"])
def healthz() -> dict:
    try:
        inference.get_finetuned()
        model_ok = True
    except Exception:
        model_ok = False
    supabase_ok = db.ping()
    if not (model_ok and supabase_ok):
        raise HTTPException(status_code=503, detail={
            "model_loader": model_ok, "supabase": supabase_ok})
    return {"status": "ok", "model_loader": model_ok,
            "supabase": supabase_ok}


@app.get("/version", tags=["ops"])
def version() -> dict:
    return {
        "git_sha": _git_sha(),
        "pytorch_version": torch.__version__,
        "base_model": "distilbert-base-uncased",
        "supabase_project_ref": db.project_ref(),
    }
