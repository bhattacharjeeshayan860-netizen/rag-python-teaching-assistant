"""
Unit tests for CLI module.
"""
import os
import tempfile
from unittest.mock import patch, MagicMock

import pytest

# Set test environment variables
os.environ["EMBED_URL"] = "http://fake-url:11434/api/embeddings"
os.environ["GEN_URL"] = "http://fake-url:11434/api/generate"
os.environ["MODEL_NAME"] = "test-model"
os.environ["OUTPUT_FILE"] = "test_output.json"
os.environ["EMBEDDINGS_OUTPUT_FILE"] = "test_embeddings.joblib"
os.environ["JSON_FOLDER"] = "test_json"


def test_cli_import():
    """Test that CLI module can be imported."""
    from cli import main
    assert callable(main)


def test_cli_help():
    """Test CLI help output."""
    import subprocess
    import sys
    
    result = subprocess.run(
        [sys.executable, "cli.py", "--help"],
        capture_output=True,
        text=True,
        cwd=os.getcwd()
    )
    
    assert result.returncode == 0
    assert "--skip-transcription" in result.stdout
    assert "--json-dir" in result.stdout
    assert "--embed" in result.stdout
    assert "--serve" in result.stdout


@patch("cli.mp3_to_json")
@patch("cli.logging")
def test_cli_skip_transcription(mock_logging, mock_mp3_to_json):
    """Test CLI with --skip-transcription flag."""
    # Mock the main function in mp3_to_json
    mock_mp3_to_json.main = MagicMock()
    
    # Import and run CLI
    from cli import main
    
    # Test with skip-transcription
    with patch("sys.argv", ["cli.py", "--skip-transcription"]):
        with patch.dict(os.environ, {"JSON_FOLDER": "test_json"}):
            result = main()
    
    assert result == 0
    mock_mp3_to_json.main.assert_called_once_with(skip_transcription=True, json_folder="test_json")


@patch("cli.embedding_pipeline")
@patch("cli.logging")
def test_cli_embed(mock_logging, mock_embedding_pipeline):
    """Test CLI with --embed flag."""
    # Mock the main function in embedding_pipeline
    mock_embedding_pipeline.main = MagicMock()
    
    # Import and run CLI
    from cli import main
    
    # Test with embed
    with patch("sys.argv", ["cli.py", "--embed"]):
        result = main()
    
    assert result == 0
    mock_embedding_pipeline.main.assert_called_once()


@patch("cli.app")
@patch("cli.logging")
def test_cli_serve(mock_logging, mock_fastapi_app):
    """Test CLI with --serve flag."""
    # Mock the FastAPI app
    mock_app = MagicMock()
    mock_fastapi_app.app = mock_app
    
    # Import and run CLI
    from cli import main
    
    # Test with serve
    with patch("sys.argv", ["cli.py", "--serve"]):
        with patch("cli.uvicorn") as mock_uvicorn:
            result = main()
    
    assert result == 0
    mock_uvicorn.run.assert_called_once()


@patch("cli.mp3_to_json")
@patch("cli.logging")
def test_cli_default_behavior(mock_logging, mock_mp3_to_json):
    """Test CLI default behavior (no flags)."""
    # Mock the main function in mp3_to_json
    mock_mp3_to_json.main = MagicMock()
    
    # Import and run CLI
    from cli import main
    
    # Test default (should call mp3_to_json with skip_transcription=False)
    with patch("sys.argv", ["cli.py"]):
        with patch.dict(os.environ, {"JSON_FOLDER": "test_json"}):
            result = main()
    
    assert result == 0
    mock_mp3_to_json.main.assert_called_once_with(skip_transcription=False, json_folder="test_json")


@patch("cli.mp3_to_json")
@patch("cli.logging")
def test_cli_json_dir_override(mock_logging, mock_mp3_to_json):
    """Test CLI --json-dir override."""
    # Mock the main function in mp3_to_json
    mock_mp3_to_json.main = MagicMock()
    
    # Import and run CLI
    from cli = main
    
    # Test with json-dir override
    with patch("sys.argv", ["cli.py", "--json-dir", "custom_json"]):
        with patch.dict(os.environ, {"JSON_FOLDER": "default_json"}):
            result = main()
    
    assert result == 0
    mock_mp3_to_json.main.assert_called_once_with(skip_transcription=False, json_folder="custom_json")