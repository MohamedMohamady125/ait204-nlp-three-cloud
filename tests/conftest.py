from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAKE_EXPERIMENT_ID = "00000000-0000-0000-0000-000000000000"


@pytest.fixture
def api_client(monkeypatch):
    """TestClient with Supabase stubbed out: exercises validation and
    both model paths without any network writes."""
    from api import db

    monkeypatch.setattr(db, "serving_experiment_id",
                        lambda: FAKE_EXPERIMENT_ID)
    monkeypatch.setattr(db, "insert_prediction", lambda *a, **k: {"id": "t"})
    monkeypatch.setattr(db, "ping", lambda: True)

    from fastapi.testclient import TestClient

    from api.main import app

    return TestClient(app)
