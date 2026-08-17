"""
Adapters package for external service providers.
"""

from .embedding_provider import EmbeddingProvider
from .llm_provider import LLMProvider

__all__ = ["EmbeddingProvider", "LLMProvider"]
