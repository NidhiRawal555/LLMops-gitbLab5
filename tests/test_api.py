from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_endpoint(monkeypatch):
    monkeypatch.setattr(
        "src.api.generate_response",
        lambda text: {"response": "answer", "model": "test-model"},
    )

    response = client.post("/predict", json={"text": "A service issue"})

    assert response.status_code == 200
    assert response.json() == {"response": "answer", "model": "test-model"}


def test_predict_rejects_missing_or_empty_text():
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_predict_maps_service_validation_errors_to_422(monkeypatch):
    def reject_text(text):
        raise ValueError("text must not be empty")

    monkeypatch.setattr("src.api.generate_response", reject_text)

    response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 422
    assert response.json()["detail"] == "text must not be empty"


def test_predict_records_request_and_latency(monkeypatch):
    requests = []
    latencies = []
    monkeypatch.setattr(
        "src.api.generate_response",
        lambda text: {"response": "answer", "model": "test-model"},
    )
    monkeypatch.setattr("src.api.record_request", lambda: requests.append(None))
    monkeypatch.setattr(
        "src.api.record_latency",
        lambda seconds: latencies.append(seconds),
    )

    response = client.post("/predict", json={"text": "A service issue"})

    assert response.status_code == 200
    assert len(requests) == 1
    assert len(latencies) == 1
    assert latencies[0] >= 0


def test_metrics_endpoint(monkeypatch):
    monkeypatch.setattr(
        "src.api.get_metrics", lambda: {"request_count": 2, "average_latency": 0.1}
    )

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.json()["request_count"] == 2
