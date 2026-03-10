import requests
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ==============================
# Configuration
# ==============================

EMBED_MODEL = "bge-m3"
LLM_MODEL = "llama3.1:8b"

EMBED_URL = "http://localhost:11434/api/embed"
GEN_URL = "http://localhost:11434/api/generate"

TOP_K = 3


# ==============================
# Embedding Function
# ==============================

def create_embedding(text_list):
    """
    Generate embeddings for a list of texts using Ollama.

    Args:
        text_list (list[str]): List of texts

    Returns:
        list: Embedding vectors
    """

    response = requests.post(
        EMBED_URL,
        json={
            "model": EMBED_MODEL,
            "input": text_list
        }
    )

    response.raise_for_status()
    return response.json()["embeddings"]


# ==============================
# LLM Inference
# ==============================

def run_inference(prompt):
    """
    Send prompt to the LLM and return the generated response.
    """

    response = requests.post(
        GEN_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    response.raise_for_status()
    return response.json()["response"]


# ==============================
# Time Formatting
# ==============================

def format_timestamp(seconds):
    """Convert seconds to MM:SS format."""
    minutes = seconds // 60
    seconds = seconds % 60
    return f"{minutes}:{seconds:02d}"


# ==============================
# Context Retrieval
# ==============================

def retrieve_context(df, query_embedding):
    """
    Find top relevant chunks using cosine similarity.
    """

    embedding_matrix = np.vstack(df["embedding"])

    similarities = cosine_similarity(
        embedding_matrix,
        [query_embedding]
    ).flatten()

    top_indices = np.argpartition(similarities, -TOP_K)[-TOP_K:]
    top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]

    return df.iloc[top_indices]


# ==============================
# Context Builder
# ==============================

def build_context(chunks_df):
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

def build_prompt(context, question):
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

def main():

    # Load embeddings database
    df = joblib.load("embeddings.joblib")

    # User query
    question = input("Ask a Question: ")

    # Generate query embedding
    question_embedding = create_embedding([question])[0]

    # Retrieve relevant chunks
    relevant_chunks = retrieve_context(df, question_embedding)

    # Build context
    context = build_context(relevant_chunks)

    # Create prompt
    prompt = build_prompt(context, question)

    # Run LLM
    response = run_inference(prompt)

    print("\nAnswer:\n")
    print(response)

    # Save output
    with open("response.txt", "w", encoding="utf-8") as f:
        f.write(response)



# Entry Point

if __name__ == "__main__":
    main()