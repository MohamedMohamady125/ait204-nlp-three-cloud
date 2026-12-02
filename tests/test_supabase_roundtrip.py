"""Round-trip against the real Supabase project: each /predict call
must write an nlp.predictions row joined to an nlp.experiments row.
Env-gated; cleans up after itself."""

import os

import pytest

needs_supabase = pytest.mark.skipif(
    not (os.environ.get("SUPABASE_URL")
         and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")),
    reason="SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set",
)

PROBE = "Congratulations! You have won a $1000 gift card. Reply CLAIM."


@needs_supabase
def test_predict_writes_row_joined_to_experiment():
    from fastapi.testclient import TestClient

    from api import db
    from api.main import app
    from shared.text import request_hash

    client = TestClient(app)
    resp = client.post("/predict", json={"text": PROBE})
    assert resp.status_code == 200
    body = resp.json()
    h = request_hash(PROBE)
    assert body["request_hash"] == h

    try:
        rows = (db.nlp().table("predictions")
                .select("id, fine_tuned_output, zero_shot_output, "
                        "latency_ms, served_by_experiment_id, "
                        "experiments(id, base_model)")
                .eq("request_hash", h)
                .order("created_at", desc=True).limit(1).execute()).data
        assert rows, "prediction row was not written"
        row = rows[0]
        assert row["fine_tuned_output"] == body["label"]
        assert row["latency_ms"] > 0
        # the join proves the foreign key resolves to a real experiment
        assert row["experiments"]["id"] == body["served_by_experiment_id"]
        assert row["experiments"]["base_model"] != "zero_shot"
    finally:
        db.nlp().table("predictions").delete().eq(
            "request_hash", h).execute()
