from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from adapters.embedding_provider import EmbeddingProvider
from adapters.llm_provider import LLMProvider
from config import config

# ==============================
# Configuration
# ==============================

TOP_K = 3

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
# Context Retrieval
# ==============================


def retrieve_context(df: Any, query_embedding: list[float]) -> Any:
    """
    Find top relevant chunks using cosine similarity.
    """

    embedding_matrix = np.vstack(df["embedding"])

    similarities = cosine_similarity(embedding_matrix, [query_embedding]).flatten()

    # Handle cases where df has fewer than TOP_K rows
    k = min(len(df), TOP_K)

    if k == 0:
        return df.iloc[0:0]

    top_indices = np.argpartition(similarities, -k)[-k:]
    top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]

    return df.iloc[top_indices]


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
You are an AI Teaching Assistant helping students "
"understand Python programming.

Your job is to answer the student's question using ONLY the lecture context
provided below.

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


def main() -> None:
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
        # Load embeddings database
        df = joblib.load(config.EMBEDDINGS_OUTPUT_FILE)

        # User query
        question = input("Ask a Question: ")

        # Generate query embedding
        question_embedding = create_embedding([question], embedding_provider)[0]

        # Retrieve relevant chunks
        relevant_chunks = retrieve_context(df, question_embedding)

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
