import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from adapters.embedding_provider import EmbeddingProvider
from adapters.llm_provider import LLMProvider
from config import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fastapi_app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Startup: Initialize providers
    logger.info("Initializing providers...")
    app.state.embedding_provider = EmbeddingProvider(
        base_url=config.EMBED_URL,
        model_name=config.MODEL_NAME,
        dimension=config.EMBEDDING_DIMENSION,
        max_retries=config.MAX_RETRIES,
        backoff_factor=config.BACKOFF_FACTOR,
        timeout=config.REQUEST_TIMEOUT,
    )
    app.state.llm_provider = LLMProvider(
        base_url=config.GEN_URL,
        model_name=config.MODEL_NAME,
        max_retries=config.MAX_RETRIES,
        backoff_factor=config.BACKOFF_FACTOR,
        timeout=config.REQUEST_TIMEOUT,
    )
    yield
    # Shutdown: Close providers
    logger.info("Shutting down providers...")
    if hasattr(app.state, "embedding_provider"):
        app.state.embedding_provider.close()
    if hasattr(app.state, "llm_provider"):
        app.state.llm_provider.close()


app = FastAPI(title="RAG-based AI API", lifespan=lifespan)


# Models
class AskRequest(BaseModel):
    prompt: str


class AskResponse(BaseModel):
    response: str


class EmbedRequest(BaseModel):
    texts: list[str]


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]


# Endpoints
@app.get("/health")
async def health() -> dict[str, str]:
    """Check API health."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    """Generate text from a prompt."""
    try:
        response_text = app.state.llm_provider.generate(request.prompt)
        return AskResponse(response=response_text)
    except Exception as e:
        logger.error(f"Error in /ask: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest) -> EmbedResponse:
    """Generate embeddings for a list of texts."""
    try:
        embeddings = app.state.embedding_provider.embed(request.texts)
        return EmbedResponse(embeddings=embeddings)
    except Exception as e:
        logger.error(f"Error in /embed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
