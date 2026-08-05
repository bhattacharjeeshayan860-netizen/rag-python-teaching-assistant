import os
import json
import pandas as pd
import joblib
from typing import List

from adapters.embedding_provider import EmbeddingProvider
from config import config


def process_json_files(folder_path: str, embedding_provider: EmbeddingProvider) -> List[dict]:
    """
    Read JSON files, generate embeddings, and return structured data.

    Args:
        folder_path (str): Folder containing JSON lecture chunks.
        embedding_provider: Provider for generating embeddings

    Returns:
        list: List of processed chunk dictionaries.
    """

    all_chunks = []
    chunk_id = 0

    json_files = os.listdir(folder_path)

    for json_file in json_files:
        file_path = os.path.join(folder_path, json_file)

        with open(file_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        print(f"Creating embeddings for {json_file}")

        texts = [chunk["text"] for chunk in content["chunks"]]
        embeddings = embedding_provider.embed(texts)

        for i, chunk in enumerate(content["chunks"]):
            chunk["embedding"] = embeddings[i]
            chunk["chunk_id"] = chunk_id

            all_chunks.append(chunk)
            chunk_id += 1

    return all_chunks


def main():
    """
    Main pipeline:
    1. Process JSON files
    2. Convert to DataFrame
    3. Save embeddings
    """
    
    # Initialize embedding provider with config
    embedding_provider = EmbeddingProvider(
        base_url=config.EMBED_URL,
        model_name=config.MODEL_NAME,
        dimension=config.EMBEDDING_DIMENSION,
        max_retries=config.MAX_RETRIES,
        backoff_factor=config.BACKOFF_FACTOR,
        timeout=config.REQUEST_TIMEOUT,
    )
    
    try:
        chunks = process_json_files(config.JSON_FOLDER, embedding_provider)

        df = pd.DataFrame.from_records(chunks)

        joblib.dump(config.EMBEDDINGS_OUTPUT_FILE, df)

        print(f"\nSaved embeddings to {config.EMBEDDINGS_OUTPUT_FILE}")
        print(f"Total chunks processed: {len(df)}")
    finally:
        embedding_provider.close()


if __name__ == "__main__":
    main()