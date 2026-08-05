"""
Unit tests for embedding pipeline.
"""
import os
import tempfile
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
import pytest

# Set test environment variables
os.environ["EMBED_URL"] = "http://fake-url:11434/api/embeddings"
os.environ["GEN_URL"] = "http://fake-url:11434/api/generate"
os.environ["MODEL_NAME"] = "test-model"
os.environ["OUTPUT_FILE"] = "test_output.json"
os.environ["EMBEDDINGS_OUTPUT_FILE"] = "test_embeddings.joblib"
os.environ["JSON_FOLDER"] = "test_json"
os.environ["MAX_RETRIES"] = "0"  # Disable retries for faster testing
os.environ["BACKOFF_FACTOR"] = "2.0"
os.environ["REQUEST_TIMEOUT"] = "0.1"

from embedding_pipeline import process_json_files, main


def create_test_json_file(filepath, title="Test Video", number="1"):
    """Create a test JSON file."""
    data = {
        "video_title": title,
        "video_number": number,
        "chunks": [
            {
                "number": number,
                "title": title,
                "start": 0,
                "end": 10,
                "text": "This is a test chunk."
            },
            {
                "number": number,
                "title": title,
                "start": 10,
                "end": 20,
                "text": "This is another test chunk."
            }
        ],
        "full_text": "This is a test chunk. This is another test chunk."
    }
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        import json
        json.dump(data, f, indent=2)


def test_process_json_files_with_mock_provider():
    """Test processing JSON files with mocked embedding provider."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test JSON file
        json_file = os.path.join(temp_dir, "test_video_1.json")
        create_test_json_file(json_file, "Test Video", "1")
        
        # Mock embedding provider
        mock_provider = Mock()
        mock_provider.embed.return_value = [
            [0.1, 0.2, 0.3],  # embedding for first chunk
            [0.4, 0.5, 0.6]   # embedding for second chunk
        ]
        
        # Process files
        chunks = process_json_files(temp_dir, mock_provider)
        
        # Check results
        assert len(chunks) == 2
        assert chunks[0]["video_title"] == "Test Video"
        assert chunks[0]["video_number"] == "1"
        assert chunks[0]["chunk_id"] == 0
        assert chunks[0]["embedding"] == [0.1, 0.2, 0.3]
        assert chunks[1]["chunk_id"] == 1
        assert chunks[1]["embedding"] == [0.4, 0.5, 0.6]
        
        # Check that embed method was called correctly
        mock_provider.embed.assert_called_once_with([
            "This is a test chunk.",
            "This is another test chunk."
        ])


@patch("embedding_pipeline.EmbeddingProvider")
@patch("joblib.dump")
@patch("embedding_pipeline.pd.DataFrame.from_records")
def test_main_function(mock_from_records, mock_joblib_dump, mock_embedding_provider_class):
    """Test main function."""
    # Mock EmbeddingProvider
    mock_provider_instance = Mock()
    mock_provider_instance.embed.return_value = [[0.1, 0.2, 0.3]]
    mock_embedding_provider_class.return_value = mock_provider_instance
    
    # Mock DataFrame creation
    mock_df = Mock()
    mock_from_records.return_value = mock_df
    
    # Mock joblib.dump
    mock_joblib_dump.return_value = None
    
    # Set environment for output file
    os.environ["EMBEDDINGS_OUTPUT_FILE"] = "test_output.joblib"
    
    # Run main
    main()
    
    # Check that EmbeddingProvider was instantiated with correct params
    mock_embedding_provider_class.assert_called_once()
    call_args = mock_embedding_provider_class.call_args[1]  # keyword arguments
    assert call_args["base_url"] == "http://fake-url:11434/api/embeddings"
    assert call_args["model_name"] == "test-model"
    assert call_args["dimension"] == 1536  # default from config
    assert call_args["max_retries"] == 0
    assert call_args["backoff_factor"] == 2.0
    assert call_args["timeout"] == 0.1
    
    # Check that joblib.dump was called with correct file
    mock_joblib_dump.assert_called_once()
    args, kwargs = mock_joblib_dump.call_args
    assert args[0] == "test_output.joblib"  # output file
    assert isinstance(args[1], pd.DataFrame)  # dataframe
    
    # Check cleanup
    mock_provider_instance.close.assert_called_once()