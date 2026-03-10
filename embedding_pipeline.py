import os
import json
import requests
import pandas as pd
import joblib


OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"
JSON_FOLDER = "json"
OUTPUT_FILE = "embeddings.joblib"


def create_embeddings(text_list):
    """
    Generate embeddings for a list of texts using Ollama.

    Args:
        text_list (list[str]): List of text chunks.

    Returns:
        list: List of embeddings.
    """

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "input": text_list
        }
    )

    response.raise_for_status()
    return response.json()["embeddings"]


def process_json_files(folder_path):
    """
    Read JSON files, generate embeddings, and return structured data.

    Args:
        folder_path (str): Folder containing JSON lecture chunks.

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
        embeddings = create_embeddings(texts)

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

    chunks = process_json_files(JSON_FOLDER)

    df = pd.DataFrame.from_records(chunks)

    joblib.dump(df, OUTPUT_FILE)

    print(f"\nSaved embeddings to {OUTPUT_FILE}")
    print(f"Total chunks processed: {len(df)}")


if __name__ == "__main__":
    main()