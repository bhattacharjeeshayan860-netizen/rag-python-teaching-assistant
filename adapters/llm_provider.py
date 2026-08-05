"""
LLM provider adapter with retry logic and deterministic fallback.
"""
import hashlib
import logging
import time
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


class LLMProvider:
    """Handles text generation with retry logic and deterministic fallback."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        timeout: float = 30.0,
    ):
        self.base_url = base_url
        self.model_name = model_name
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.timeout = timeout
        self.client = httpx.Client(timeout=timeout)

    def generate(self, prompt: str) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input text prompt
            
        Returns:
            Generated text response
        """
        if not prompt:
            return ""

        # Try the HTTP endpoint with retries
        for attempt in range(self.max_retries + 1):
            try:
                logger.debug(
                    f"Attempting to generate text from {self.base_url} "
                    f"(attempt {attempt + 1}/{self.max_retries + 1})"
                )
                
                response = self.client.post(
                    self.base_url,
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "stream": False
                    }
                )
                response.raise_for_status()
                
                result = response.json()
                generated_text = result.get("response", "")
                
                if generated_text is not None:
                    logger.info(f"Successfully generated text for prompt (length: {len(prompt)})")
                    return generated_text
                else:
                    logger.warning(
                        f"Unexpected response format from LLM service: {result}"
                    )
                    
            except Exception as e:
                logger.warning(
                    f"LLM generation request failed (attempt {attempt + 1}/{self.max_retries + 1}): {e}"
                )
                
                if attempt < self.max_retries:
                    # Exponential backoff
                    sleep_time = self.backoff_factor ** attempt
                    logger.debug(f"Sleeping {sleep_time}s before retry")
                    time.sleep(sleep_time)
                else:
                    logger.error("All LLM generation attempts failed, falling back to deterministic response")

        # Fallback to deterministic dummy response
        logger.info("Using deterministic dummy response")
        return self._dummy_generation(prompt)

    def _dummy_generation(self, prompt: str) -> str:
        """
        Generate deterministic dummy response from prompt using SHA-256 hash.
        
        Algorithm:
        1. Hash prompt with SHA-256
        2. Use hash to seed a deterministic response selection
        3. Return a canned response based on hash value
        """
        # Hash the prompt
        hash_int = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest(), 16)
        
        # Deterministic responses based on hash value
        responses = [
            "I understand your question. Based on the available information, I cannot provide a specific answer as the language model is currently unavailable.",
            "The system is running in offline mode. For accurate responses, please ensure the LLM service is properly configured and accessible.",
            "This is a deterministic fallback response. In production, this would be replaced with actual LLM-generated content.",
            "Due to connectivity issues with the language model service, I'm providing a placeholder response. Please check your network and service configuration.",
            "The requested information cannot be generated at this time. This response is generated deterministically for testing purposes."
        ]
        
        # Select response based on hash
        selected_response = responses[hash_int % len(responses)]
        
        # Add some variation based on the prompt hash to make it seem more responsive
        prompt_hash_mod = hash_int % 100
        if prompt_hash_mod < 10:
            selected_response += f" (Hash: {hash_int % 1000})"
            
        return selected_response

    def close(self):
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()