"""
Embedding provider adapter with retry logic and deterministic fallback.
"""
import hashlib
import logging
import time
from typing import List, Optional

import httpx
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingProvider:
    """Handles embedding generation with retry logic and deterministic fallback."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        dimension: int = 1536,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        timeout: float = 10.0,
    ):
        self.base_url = base_url
        self.model_name = model_name
        self.dimension = dimension
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.timeout = timeout
        self.client = httpx.Client(timeout=timeout)

    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors (list of floats)
        """
        if not texts:
            return []

        # Try the HTTP endpoint with retries
        for attempt in range(self.max_retries + 1):
            try:
                logger.debug(
                    f"Attempting to get embeddings from {self.base_url} "
                    f"(attempt {attempt + 1}/{self.max_retries + 1})"
                )
                
                response = self.client.post(
                    self.base_url,
                    json={
                        "model": self.model_name,
                        "input": texts
                    }
                )
                response.raise_for_status()
                
                result = response.json()
                embeddings = result.get("embeddings")
                
                if embeddings is not None and len(embeddings) == len(texts):
                    logger.info(f"Successfully got embeddings for {len(texts)} texts")
                    return embeddings
                else:
                    logger.warning(
                        f"Unexpected response format from embedding service: {result}"
                    )
                    
            except Exception as e:
                logger.warning(
                    f"Embedding request failed (attempt {attempt + 1}/{self.max_retries + 1}): {e}"
                )
                
                if attempt < self.max_retries:
                    # Exponential backoff
                    sleep_time = self.backoff_factor ** attempt
                    logger.debug(f"Sleeping {sleep_time}s before retry")
                    time.sleep(sleep_time)
                else:
                    logger.error("All embedding attempts failed, falling back to deterministic embeddings")

        # Fallback to deterministic dummy embeddings
        logger.info(f"Using deterministic dummy embeddings for {len(texts)} texts")
        return [self._dummy_embedding(text) for text in texts]

    def _dummy_embedding(self, text: str) -> List[float]:
        """
        Generate deterministic dummy embedding from text using SHA-256 hash.
        
        Algorithm:
        1. Hash text with SHA-256
        2. Convert hash to numeric array
        3. Repeat/trim to desired dimension
        4. Normalize to unit vector
        """
        # Hash the text
        hash_bytes = hashlib.sha256(text.encode("utf-8")).digest()
        
        # Convert to float32 array
        arr = np.frombuffer(hash_bytes, dtype=np.uint8).astype(np.float32)
        
        # Repeat or trim to desired dimension
        if len(arr) >= self.dimension:
            emb = arr[:self.dimension]
        else:
            # Repeat the array to reach desired dimension
            repeats = int(np.ceil(self.dimension / len(arr)))
            emb = np.tile(arr, repeats)[:self.dimension]
        
        # Normalize to unit vector (avoid division by zero)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        else:
            # If all zeros, return a unit vector along first dimension
            emb = np.zeros(self.dimension)
            emb[0] = 1.0
            
        return emb.tolist()

    def close(self):
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()