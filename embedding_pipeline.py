import json
import logging
import os
from typing import Any

import joblib
import pandas as pd
import faiss
import numpy as np
from adapters.embedding_provider import EmbeddingProvider
from config import config

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def process_json_files(
    folder_path: str, embedding_provider: EmbeddingProvider
) -> list[dict[str, Any]]:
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

    if not os.path.exists(folder_path):
        logger.error(f"Folder path does not exist: {folder_path}")
        return []

    json_files = [f for f in os.listdir(folder_path) if f.endswith(".json")]

    if not json_files:
        logger.warning(f"No JSON files found in {folder_path}")
        return []

    for json_file in json_files:
        file_path = os.path.join(folder_path, json_file)

        try:
            with open(file_path, encoding="utf-8") as f:
                content = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to decode JSON in {json_file}: {e}")
            continue
        except Exception as e:
            logger.error(f"Failed to read {json_file}: {e}")
            continue

        if "chunks" not in content:
            logger.error(f"Missing 'chunks' key in {json_file}")
            continue

        logger.info(f"Creating embeddings for {json_file}")

        try:
            texts = []
            for i, chunk in enumerate(content["chunks"]):
                if "text" not in chunk:
                    logger.error(f"Missing 'text' key in chunk {i} of {json_file}")
                    continue
                texts.append(chunk["text"])

            if not texts:
                logger.warning(f"No valid text chunks found in {json_file}")
                continue

            embeddings = embedding_provider.embed(texts)

            valid_texts_count = 0
            for i, chunk in enumerate(content["chunks"]):
                if "text" not in chunk:
                    continue

                chunk["embedding"] = embeddings[valid_texts_count]
                chunk["chunk_id"] = chunk_id
                chunk["video_title"] = content.get("video_title", "Unknown Title")
                chunk["video_number"] = content.get("video_number", 0)

                all_chunks.append(chunk)
                chunk_id += 1
                valid_texts_count += 1

        except Exception as e:
            logger.error(f"Error processing {json_file}: {e}")
            continue

    return all_chunks


def main() -> None:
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

        if not chunks:
            logger.warning(
                "No chunks were processed. Embedding database will not be updated."
            )
            return

        df = pd.DataFrame.from_records(chunks)

        # Save standard joblib embeddings (fallback)
        joblib.dump(config.EMBEDDINGS_OUTPUT_FILE, df)

        # Save FAISS index and metadata
        embeddings_matrix = np.array(df["embedding"].tolist()).astype("float32")
        # Normalize for cosine similarity with IndexFlatIP
        faiss.normalize_L2(embeddings_matrix)
        
        index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        index.add(embeddings_matrix)
        faiss.write_index(index, config.FAISS_INDEX_FILE)

        # Save metadata (excluding full embedding column for efficiency)
        metadata_df = df.drop(columns=["embedding"])
        metadata_df.to_json(config.METADATA_FILE, orient="records", indent=4)

        logger.info(f"Saved embeddings to {config.EMBEDDINGS_OUTPUT_FILE}")
        logger.info(f"Saved FAISS index to {config.FAISS_INDEX_FILE}")
        logger.info(f"Saved metadata to {config.METADATA_FILE}")
        logger.info(f"Total chunks processed: {len(df)}")
    except Exception as e:
        logger.error(f"Error in embedding pipeline: {e}")
    finally:
        embedding_provider.close()


if __name__ == "__main__":
    main()
