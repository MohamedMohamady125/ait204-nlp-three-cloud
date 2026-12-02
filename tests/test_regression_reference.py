"""Regression test: a frozen reference input must keep producing the
same output. Catches silent checkpoint or tokenizer changes."""

import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "reference.json"


@pytest.mark.skipif(not FIXTURE.exists(),
                    reason="reference fixture not generated yet")
def test_reference_prediction_is_stable(api_client):
    ref = json.loads(FIXTURE.read_text())
    resp = api_client.post("/predict", json={"text": ref["text"]})
    assert resp.status_code == 200
    body = resp.json()

    assert body["label"] == ref["label"]
    assert abs(body["confidence"] - ref["confidence"]) < 0.02
    assert body["request_hash"] == ref["request_hash"]
