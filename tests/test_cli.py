"""
Unit tests for CLI module.
"""

import os
from unittest.mock import MagicMock, patch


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
        cwd=os.getcwd(),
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
    from config import config

    # Test with skip-transcription
    with patch("sys.argv", ["cli.py", "--skip-transcription"]):
        with patch.dict(os.environ, {"JSON_FOLDER": "test_json"}):
            config.JSON_FOLDER = "test_json"
            result = main()
            config.JSON_FOLDER = "json"  # Reset

    assert result == 0
    mock_mp3_to_json.main.assert_called_once_with(
        skip_transcription=True, json_folder="test_json"
    )


@patch("cli.logging")
def test_cli_serve(mock_logging):
    """Test CLI with --serve flag."""

    # Import and run CLI
    from cli import main

    # Test with serve
    with patch("sys.argv", ["cli.py", "--serve"]):
        with patch("cli.uvicorn.run") as mock_uvicorn:
            result = main()

    assert result == 0
    mock_uvicorn.assert_called_once()


@patch("cli.mp3_to_json")
@patch("cli.logging")
def test_cli_default_behavior(mock_logging, mock_mp3_to_json):
    """Test CLI default behavior (no flags)."""
    # Mock the main function in mp3_to_json
    mock_mp3_to_json.main = MagicMock()

    # Import and run CLI
    from cli import main
    from config import config

    # Test default (should call mp3_to_json with skip_transcription=False)
    with patch("sys.argv", ["cli.py"]):
        with patch.dict(os.environ, {"JSON_FOLDER": "test_json"}):
            config.JSON_FOLDER = "test_json"
            result = main()
            config.JSON_FOLDER = "json"  # Reset

    assert result == 0
    mock_mp3_to_json.main.assert_called_once_with(
        skip_transcription=False, json_folder="test_json"
    )
