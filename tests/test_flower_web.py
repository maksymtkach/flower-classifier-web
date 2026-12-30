import pytest
from fastapi.testclient import TestClient

from src import flower_web


@pytest.fixture
def client(monkeypatch, fake_model):
    """Start the app with a fake model, so no model file is needed."""
    monkeypatch.setattr(flower_web, "load_model", lambda path: fake_model)
    with TestClient(flower_web.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_home_shows_upload_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert 'type="file"' in response.text


def test_predict_returns_flower_and_confidence(client, fake_model, make_image_bytes):
    photo = make_image_bytes(image_format="JPEG")

    response = client.post(
        "/predict", files={"file": ("flower.jpg", photo, "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == "sunflowers"
    assert response.json()["confidence"] == pytest.approx(0.7)
    assert fake_model.received.shape == (1, 224, 224, 3)


def test_predict_rejects_other_files(client):
    response = client.post(
        "/predict", files={"file": ("fake.jpg", b"just text", "image/jpeg")}
    )

    assert response.status_code == 400
    assert "image" in response.json()["detail"]


def test_predict_without_file(client):
    assert client.post("/predict").status_code == 422
