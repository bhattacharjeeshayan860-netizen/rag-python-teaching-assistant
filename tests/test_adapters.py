"""
Unit tests for adapters module.
"""
import json
import os
from unittest.mock import Mock, patch

import pytest

# Set test environment variables before importing
os.environ["EMBED_URL"] = "http://fake-url:11434/api/embeddings"
os.environ["GEN_URL"] = "http://fake-url:11434/api/generate"
os.environ["MODEL_NAME"] = "test-model"
os.environ["MAX_RETRIES"] = "1"
os.environ["BACKOFF_FACTOR"] = "2.0"
os.environ["REQUEST_TIMEOUT"] = "0.1"

from adapters.embedding_provider import EmbeddingProvider
from adapters.llm_provider import LLMProvider


class TestEmbeddingProvider:
    """Test cases for EmbeddingProvider."""

    def test_deterministic_embedding_same_input(self):
        """Test that same input produces same embedding."""
        provider = EmbeddingProvider(
            base_url="http://fake-url",
            model_name="test",
            dimension=128,
            max_retries=0,  # Disable retries for faster testing
        )
        
        text1 = "Hello world"
        text2 = "Hello world"
        text3 = "Different text"
        
        emb1 = provider._dummy_embedding(text1)
        emb2 = provider._dummy_embedding(text2)
        emb3 = provider._dummy_embedding(text3)
        
        # Same inputs should produce same embeddings
        assert emb1 == emb2
        # Different inputs should produce different embeddings
        assert emb1 != emb3
        
        # Check dimension
        assert len(emb1) == 128
        
        # Check normalization (should be unit vector)
        import numpy as np
        norm = np.linalg.norm(emb1)
        assert abs(norm - 1.0) < 1e-6

    @patch("httpx.Client.post")
    def test_embed_success(self, mock_post):
        """Test successful embedding generation."""
        # Mock successful response
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        }
        mock_post.return_value = mock_response
        
        provider = EmbeddingProvider(
            base_url="http://fake-url",
            model_name="test",
            max_retries=0,
        )
        
        texts = ["Hello", "World"]
        embeddings = provider.embed(texts)
        
        assert embeddings == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        mock_post.assert_called_once()

    @patch("httpx.Client.post")
    def test_embed_fallback_on_failure(self, mock_post):
        """Test fallback to deterministic embeddings on failure."""
        # Mock failed response
        mock_post.side_effect = Exception("Connection failed")
        
        provider = EmbeddingProvider(
            base_url="http://fake-url",
            model_name="test",
            dimension=64,
            max_retries=0,
        )
        
        texts = ["Hello", "World"]
        embeddings = provider.embed(texts)
        
        # Should get deterministic embeddings
        assert len(embeddings) == 2
        assert len(embeddings[0]) == 64
        assert len(embeddings[1]) == 64
        
        # Should be normalized
        import numpy as np
        norm1 = np.linalg.norm(embeddings[0])
        norm2 = np.linalg.norm(embeddings[1])
        assert abs(norm1 - 1.0) < 1e-6
        assert abs(norm2 - 1.0) < 1e-6

    @patch("httpx.Client.post")
    def test_embed_retry_logic(self, mock_post):
        """Test retry logic with eventual success."""
        # Fail first two times, succeed on third
        mock_response_fail = Mock()
        mock_response_fail.raise_for_status.side_effect = Exception("Failed")
        
        mock_response_success = Mock()
        mock_response_success.raise_for_status.return_value = None
        mock_response_success.json.return_value = {
            "embeddings": [[0.7, 0.8, 0.9]]
        }
        
        mock_post.side_effect = [
            Exception("Failed 1"),
            Exception("Failed 2"),
            mock_response_success
        ]
        
        provider = EmbeddingProvider(
            base_url="http://fake-url",
            model_name="test",
            max_retries=3,
            backoff_factor=0.01,  # Fast backoff for testing
        )
        
        texts = ["Test"]
        embeddings = provider.embed(texts)
        
        assert embeddings == [[0.7, 0.8, 0.9]]
        assert mock_post.call_count == 3

    def test_empty_input(self):
        """Test handling of empty input."""
        provider = EmbeddingProvider(
            base_url="http://fake-url",
            model_name="test",
            max_retries=0,
        )
        
        embeddings = provider.embed([])
        assert embeddings == []


class TestLLMProvider:
    """Test cases for LLMProvider."""

    def test_deterministic_generation(self):
        """Test that same prompt produces same response."""
        provider = LLMProvider(
            base_url="http://fake-url",
            model_name="test",
            max_retries=0,
        )
        
        prompt1 = "What is AI?"
        prompt2 = "What is AI?"
        prompt3 = "What is ML?"
        
        resp1 = provider._dummy_generation(prompt1)
        resp2 = provider._dummy_generation(prompt2)
        resp3 = provider._dummy_generation(prompt3)
        
        # Same prompts should produce same responses
        assert resp1 == resp2
        # Different prompts may produce different responses (not guaranteed but likely)
        # We'll just check they're strings
        assert isinstance(resp1, str)
        assert isinstance(resp3, str)
        assert len(resp1) > 0
        assert len(resp3) > 0

    @patch("httpx.Client.post")
    def test_generate_success(self, mock_post):
        """Test successful text generation."""
        # Mock successful response
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "response": "This is a test response"
        }
        mock_post.return_value = mock_response
        
        provider = LLMProvider(
            base_url="http://fake-url",
            model_name="test",
            max_retries=0,
        )
        
        prompt = "Hello"
        response = provider.generate(prompt)
        
        assert response == "This is a test response"
        mock_post.assert_called_once()

    @patch("httpx.Client.post")
    def test_generate_fallback_on_failure(self, mock_post):
        """Test fallback to deterministic response on failure."""
        # Mock failed response
        mock_post.side_effect = Exception("Connection failed")
        
        provider = LLMProvider(
            base_url="http://fake-url",
            model_name="test",
            max_retries=0,
        )
        
        prompt = "Hello"
        response = provider.generate(prompt)
        
        # Should get deterministic response
        assert isinstance(response, str)
        assert len(response) > 0
        assert "deterministic" in response.lower() or "fallback" in response.lower() or len(response) > 10

    @patch("httpx.Client.post")
    def test_generate_retry_logic(self, mock_post):
        """Test retry logic with eventual success."""
        # Fail first two times, succeed on third
        mock_response_fail = Mock()
        mock_response_fail.raise_for_status.side_effect = Exception("Failed")
        
        mock_response_success = Mock()
        mock_response_success.raise_for_status.return_value = None
        mock_response_success.json.return_value = {
            "response": "Success on third try"
        }
        
        mock_post.side_effect = [
            Exception("Failed 1"),
            Exception("Failed 2"),
            mock_response_success
        ]
        
        provider = LLMProvider(
            base_url="http://fake-url",
            model_name="test",
            max_retries=3,
            backoff_factor=0.01,  # Fast backoff for testing
        )
        
        prompt = "Test"
        response = provider.generate(prompt)
        
        assert response == "Success on third try"
        assert mock_post.call_count == 3

    def test_empty_input(self):
        """Test handling of empty input."""
        provider = LLMProvider(
            base_url="http://fake-url",
            model_name="test",
            max_retries=0,
        )
        
        response = provider.generate("")
        assert response == ""