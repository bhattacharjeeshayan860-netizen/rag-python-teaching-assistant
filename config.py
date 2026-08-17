import os

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    EMBED_URL = os.getenv("EMBED_URL", "http://localhost:11434/api/embeddings")
    GEN_URL = os.getenv("GEN_URL", "http://localhost:11434/api/generate")
    MODEL_NAME = os.getenv("MODEL_NAME", "llama2")
    OUTPUT_FILE = os.getenv("OUTPUT_FILE", "output.json")
    RESPONSE_FILE = os.getenv("RESPONSE_FILE", "response.txt")
    EMBEDDINGS_OUTPUT_FILE = os.getenv("EMBEDDINGS_OUTPUT_FILE", "embeddings.joblib")
    JSON_FOLDER = os.getenv("JSON_FOLDER", "json")
    # Additional config for adapters
    EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "1536"))
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    CACHE_DIR = os.getenv("CACHE_DIR", ".cache")
    # Retry configuration
    MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
    BACKOFF_FACTOR = float(os.getenv("BACKOFF_FACTOR", "2.0"))
    REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "10.0"))


config = Config()
