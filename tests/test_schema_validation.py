"""Schema validation for /predict: the request body is checked before
any model code runs."""


def test_valid_text_accepted(api_client):
    resp = api_client.post("/predict", json={
        "text": "WINNER!! Claim your free prize now, call 09061701461"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] in ("spam", "ham")
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["request_hash"]) == 64


def test_missing_text_rejected(api_client):
    assert api_client.post("/predict", json={}).status_code == 422


def test_empty_text_rejected(api_client):
    assert api_client.post("/predict",
                           json={"text": ""}).status_code == 422


def test_whitespace_text_rejected(api_client):
    assert api_client.post("/predict",
                           json={"text": "   \n  "}).status_code == 422


def test_oversized_text_rejected(api_client):
    assert api_client.post("/predict",
                           json={"text": "a" * 1001}).status_code == 422


def test_wrong_type_rejected(api_client):
    assert api_client.post("/predict",
                           json={"text": 1234}).status_code == 422
