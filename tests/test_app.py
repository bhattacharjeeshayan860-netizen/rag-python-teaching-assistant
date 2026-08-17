import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture
def client():
    # We need to ensure the state is initialized because TestClient
    # might not trigger the lifespan in the way we expect if not careful,
    # or we can just mock the providers on the state.
    with TestClient(app) as client:
        return client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_error(client, mocker):
    # Mock the LLM provider to raise an error
    mocker.patch(
        "adapters.llm_provider.LLMProvider.generate", side_effect=Exception("LLM Error")
    )
    # We also need to make sure the provider is on the state
    # Since TestClient might not run lifespan, we manually attach it.
    # But wait, if lifespan DOES run, it will be fine.
    # If it doesn't, we might need to mock it.

    # Let's try to mock the provider on the app.state directly
    from unittest.mock import MagicMock

    app.state.llm_provider = MagicMock()
    app.state.llm_provider.generate.side_effect = Exception("LLM Error")

    response = client.post("/ask", json={"prompt": "Hello"})

    assert response.status_code == 500
    assert response.json()["detail"] == "LLM Error"


def test_embed_error(client, mocker):
    from unittest.mock import MagicMock

    app.state.embedding_provider = MagicMock()
    app.state.embedding_provider.embed.side_effect = Exception("Embedding Error")

    response = client.post("/embed", json={"texts": ["test"]})

    assert response.status_code == 500
    assert response.json()["detail"] == "Embedding Error"
