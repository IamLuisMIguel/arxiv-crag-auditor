from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_check_healthy():
    mock_qdrant = AsyncMock()
    mock_collections = MagicMock()
    mock_collections.collections = []
    mock_qdrant.get_collections.return_value = mock_collections

    app.state.qdrant = mock_qdrant
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["qdrant"] == "connected"


def test_health_check_unhealthy_when_qdrant_down():
    mock_qdrant = AsyncMock()
    mock_qdrant.get_collections.side_effect = ConnectionError("Connection refused")

    app.state.qdrant = mock_qdrant
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "unhealthy"
    assert data["qdrant"] == "disconnected"
