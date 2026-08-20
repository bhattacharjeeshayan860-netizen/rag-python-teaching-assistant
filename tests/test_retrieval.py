import os
import json
import pytest
import numpy as np
import pandas as pd
import faiss
from unittest.mock import patch, MagicMock
from process_incoming import InMemoryRetriever, FaissRetriever

@pytest.fixture
def sample_data():
    return pd.DataFrame([
        {"embedding": [0.1, 0.0], "text": "t1", "title": "v1", "number": 1, "start": 0, "end": 5, "chunk_id": 1},
        {"embedding": [0.0, 0.1], "text": "t2", "title": "v2", "number": 2, "start": 5, "end": 10, "chunk_id": 2},
        {"embedding": [0.9, 0.9], "text": "t3", "title": "v3", "number": 3, "start": 10, "end": 15, "chunk_id": 3},
    ])

@pytest.fixture
def faiss_files(tmp_path, sample_data):
    index_file = tmp_path / "test.faiss"
    metadata_file = tmp_path / "metadata.json"
    
    # Create FAISS index
    embeddings = np.array(sample_data["embedding"].tolist()).astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(2)
    index.add(embeddings)
    faiss.write_index(index, str(index_file))
    
    # Create metadata
    metadata = sample_data.drop(columns=["embedding"]).to_dict(orient="records")
    with open(metadata_file, "w") as f:
        json.dump(metadata, f)
        
    return str(index_file), str(metadata_file)

def test_in_memory_retriever_happy_path(sample_data, tmp_path):
    emb_file = tmp_path / "emb.joblib"
    import joblib
    joblib.dump(sample_data, str(emb_file))
    
    retriever = InMemoryRetriever(str(emb_file))
    query = [0.9, 0.9]
    results = retriever.retrieve(query, top_k=1)
    
    assert len(results) == 1
    assert results.iloc[0]["text"] == "t3"

def test_in_memory_retriever_threshold(sample_data, tmp_path):
    emb_file = tmp_path / "emb.joblib"
    import joblib
    joblib.dump(sample_data, str(emb_file))
    
    retriever = InMemoryRetriever(str(emb_file))
    # Set a high threshold in the retriever logic (since it uses config.SIMILARITY_THRESHOLD)
    # But the retriever uses the global threshold. 
    # For testing, I might need to patch config.SIMILARITY_THRESHOLD
    
    with patch("process_incoming.THRESHOLD", 0.99):
        query = [0.1, 0.0]
        results = retriever.retrieve(query, top_k=1)
        assert len(results) == 0

def test_faiss_retriever_happy_path(faiss_files):
    index_file, metadata_file = faiss_files
    retriever = FaissRetriever(index_file, metadata_file)
    
    query = [0.9, 0.9]
    results = retriever.retrieve(query, top_k=1)
    
    assert len(results) == 1
    assert results.iloc[0]["text"] == "t3"

def test_faiss_retriever_fallback_missing_files(tmp_path):
    index_file = tmp_path / "non_existent.faiss"
    metadata_file = tmp_path / "non_existent.json"
    
    retriever = FaissRetriever(str(index_file), str(metadata_file))
    assert retriever.index is None
    
    results = retriever.retrieve([0.1, 0.1], top_k=1)
    assert results.empty

def test_faiss_retriever_threshold(faiss_files):
    index_file, metadata_file = faiss_files
    retriever = FaissRetriever(index_file, metadata_file)
    
    with patch("process_incoming.THRESHOLD", 0.99):
        query = [0.1, 0.0]
        results = retriever.retrieve(query, top_k=1)
        assert len(results) == 0
