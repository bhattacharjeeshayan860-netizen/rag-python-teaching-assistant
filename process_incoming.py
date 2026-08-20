import abc
import json
import os
import logging
from typing import Any, List, Optional

import joblib
import numpy as np
import pandas as pd
import faiss
from sklearn.metrics.pairwise import cosine_similarity

from adapters.embedding_provider import EmbeddingProvider
from adapters.llm_provider import LLMProvider
from config import config

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ==============================
# Retrieval Abstraction
# ==============================

class BaseRetriever(abc.ABC):
    """Abstract base class for vector retrieval."""

    @abc.abstractmethod
    def retrieve(self, query_embedding: List[float], top_k: int) -> pd.DataFrame:
        """Retrieve top_k relevant chunks."""
        pass

class InMemoryRetriever(BaseRetriever):
    """Current pandas plus cosine similarity implementation."""

    def __init__(self, embeddings_file: str):
        self.embeddings_file = embeddings_file
        self.df = None
        if os.path.exists(embeddings_file):
            self.df = joblib.load(embeddings_file)

    def retrieve(self, query_embedding: List[float], top_k: int) -> pd.DataFrame:
        if self.df is None or self.df.empty:
            return pd.DataFrame()

        embedding_matrix = np.vstack(self.df["embedding"])
        similarities = cosine_similarity(embedding_matrix, [query_embedding]).flatten()

        k = min(len(self.df), top_k)
        if k == 0:
            return pd.DataFrame()

        top_indices = np.argpartition(similarities, -k)[-k:]
        top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]
        
        results = self.df.iloc[top_indices].copy()
        results["similarity"] = similarities[top_indices]
        
        return results[results["similarity"] >= config.SIMILARITY_THRESHOLD]

class FaissRetriever(BaseRetriever):
    """Faster retrieval using FAISS index."""

    def __init__(self, index_file: str, metadata_file: str):
        self.index_file = index_file
        self.metadata_file = metadata_file
        self.index = None
        self.metadata = None

        if os.path.exists(index_file) and os.path.exists(metadata_file):
            try:
                self.index = faiss.read_index(index_file)
                with open(metadata_file, "r", encoding="utf-8") as f:
                    self.metadata = pd.DataFrame(json.load(f))
            except Exception as e:
                logger.error(f"Failed to load FAISS index/metadata: {e}. Falling back to InMemoryRetriever.")

    def retrieve(self, query_embedding: List[float], top_k: int) -> pd.DataFrame:
        if self.index is None or self.metadata is None:
            return pd.DataFrame()

        # FAISS requires float32 and 2D array
        query_vec = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
        
        # Search
        distances, indices = self.index.search(query_vec, top_k)
        
        # distances in IndexFlatIP are inner products (cosine similarity if normalized)
        # indices are row indices in the index
        
        found_indices = indices[0]
        found_distances = distances[0]

        valid_rows = []
        for idx, dist in zip(found_indices, found_distances):
            if idx != -1 and dist >= config.SIMILARITY_THRESHOLD:
                row = self.metadata.iloc[idx].to_dict()
                row["similarity"] = float(dist)
                valid_rows.append(row)
        
        if not valid_rows:
            return pd.DataFrame()
            
        return pd.DataFrame(valid_rows)

# ==============================
# Embedding Function
# ==============================

def create_embedding(
    text_list: list[str], embedding_provider: EmbeddingProvider
) -> list[list[float]]:
    """
    Generate embeddings for a list of texts using the embedding provider.

    Args:
        text_list: List of texts
        embedding_provider: Provider for generating embeddings

    Returns:
        List of embedding vectors
    """
    return embedding_provider.embed(text_list)


# ==============================
# LLM Inference
# ==============================


def run_inference(prompt: str, llm_provider: LLMProvider) -> str:
    """
    Send prompt to the LLM and return the generated response.
    
    Args:
        prompt: Input text prompt
        llm_provider: Provider for text generation
        
    Returns:
        Generated text response
    """
    return llm_provider.generate(prompt)


# ==============================
# Time Formatting
# ==============================


def format_timestamp(seconds: int) -> str:
    """Convert seconds to MM:SS format."""
    minutes = seconds // 60
    seconds = seconds % 60
    return f"{minutes}:{seconds:02d}"


# ==============================
# Context Builder
# ==============================


def build_context(chunks_df: Any) -> str:
    """
    Build formatted lecture context for the prompt.
    """

    context = ""

    for _, row in chunks_df.iterrows():
        start_time = format_timestamp(int(row["start"]))
        end_time = format_timestamp(int(row["end"]))

        context += f"""
Lecture: {row["title"]} (Video {row["number"]})
Chunk ID: {row["chunk_id"]}
Content: {row["text"]}
Start Time: {start_time}
End Time: {end_time}

"""

    return context


# ==============================
# Prompt Builder
# ==============================


def build_prompt(context: str, question: str) -> str:
    """
    Create the final prompt for the LLM.
    """

    return f"""
You are an AI Teaching Assistant helping students understand Python programming.

Your job is to answer the student's question using ONLY the lecture context provided below.

Rules:
1. Use ONLY the lecture context.
2. Do not use outside knowledge.
3. If the answer cannot be found in the lecture context, respond exactly with:
   "The lecture does not contain enough information to answer this question."
4. Explain clearly for beginners.
5. Mention lecture title and video number.
6. Do NOT invent information.

Lecture Context:
{context}

Student Question:
{question}

Answer format:

Lecture: <lecture title> (Video <number>)
Timestamp: <start time> - <end time>

Explanation:
<clear beginner explanation>
"""


# ==============================
# Main Pipeline
# ==============================


def get_retriever() -> BaseRetriever:
    """Factory function to get the appropriate retriever."""
    if config.RETRIEVER_BACKEND == "faiss":
        retriever = FaissRetriever(config.FAISS_INDEX_FILE, config.METADATA_FILE)
        if retriever.index is not None and retriever.metadata is not None:
            return retriever
        logger.warning("FAISS index or metadata missing/corrupt. Falling back to InMemoryRetriever.")
    
    return InMemoryRetriever(config.EMBEDDINGS_OUTPUT_FILE)


def main():
    # Initialize providers with config
    embedding_provider = EmbeddingProvider(
        base_url=config.EMBED_URL,
        model_name=config.MODEL_NAME,
        dimension=config.EMBEDDING_DIMENSION,
        max_retries=config.MAX_RETRIES,
        backoff_factor=config.BACKOFF_FACTOR,
        timeout=config.REQUEST_TIMEOUT,
    )

    llm_provider = LLMProvider(
        base_url=config.GEN_URL,
        model_name=config.MODEL_NAME,
        max_retries=config.MAX_RETRIES,
        backoff_factor=config.BACKOFF_FACTOR,
        timeout=config.REQUEST_TIMEOUT,
    )


    try:
        # Get retriever based on config
        retriever = get_retriever()
        
        # If FAISS is requested but files don't exist, it will fallback to InMemory internally 
        # or we can handle it here. FaissRetriever handles it in __init__.

        # User query
        question = input("Ask a Question: ")

        # Generate query embedding
        query_embedding = create_embedding([question], embedding_provider)[0]

        # Retrieve relevant chunks
        relevant_chunks = retriever.retrieve(query_embedding, config.RETRIEVAL_TOP_K)

        # Build context
        context = build_context(relevant_chunks)

        # Create prompt
        prompt = build_prompt(context, question)

        # Run LLM
        response = run_inference(prompt, llm_provider)

        print("\nAnswer:\n")
        print(response)

        # Save output
        with open(config.RESPONSE_FILE, "w", encoding="utf-8") as f:
            f.write(response)
    finally:
        embedding_provider.close()
        llm_provider.close()


# Entry Point

if __name__ == "__main__":
    main()
