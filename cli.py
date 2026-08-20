import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import uvicorn

# Add the current directory to Python path to import local modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import embedding_pipeline
import mp3_to_json
from config import config


def check_dependencies() -> None:
    """Check if required external tools are installed and warn if not."""
    logger = logging.getLogger(__name__)
    
    if shutil.which("ffmpeg") is None:
        logger.warning("Dependency warning: 'ffmpeg' not found. Video to MP3 conversion will fail.")
    
    try:
        subprocess.run(["ollama", "list"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("Dependency warning: 'ollama' not found or not responding. Inference and embeddings may fail.")


def setup_logging(log_level_str: str = "INFO") -> None:
    """Setup logging configuration."""
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)
    
    # Create logs directory if it doesn't exist
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "app.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    
    # Reduce verbosity of some libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "RAG-based AI CLI - Process audio, "
            "generate embeddings, and serve API"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --skip-transcription --json-dir json
  python cli.py --embed
  python cli.py --serve
        """,
    )
    
    parser.add_argument(
        "--skip-transcription",
        action="store_true",
        help="Skip Whisper transcription and use dummy transcripts",
    )
    
    parser.add_argument(
        "--json-dir",
        type=str,
        help=f"Directory for JSON files (default: {config.JSON_FOLDER})",
    )
    
    parser.add_argument("--embed", action="store_true", help="Run embedding pipeline")
    
    parser.add_argument(
        "--serve", action="store_true", help="Start FastAPI demo server"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: INFO)",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    # Check dependencies
    check_dependencies()
    
    # Override JSON directory if provided
    json_dir = args.json_dir if args.json_dir else config.JSON_FOLDER
    if json_dir != config.JSON_FOLDER:
        logger.info(
            f"Overriding JSON directory from config "
            f"({config.JSON_FOLDER}) to {json_dir}"
        )
        config.JSON_FOLDER = json_dir
    
    # Ensure JSON directory exists
    os.makedirs(config.JSON_FOLDER, exist_ok=True)
    
    logger.info("Starting RAG-based AI CLI")
    logger.debug(f"Arguments: {args}")
    
    try:
        if args.skip_transcription:
            logger.info("Running audio processing with skipped transcription")
            mp3_to_json.main(skip_transcription=True, json_folder=config.JSON_FOLDER)
        elif args.embed:
            logger.info("Running embedding pipeline")
            embedding_pipeline.main()
        elif args.serve:
            logger.info("Starting FastAPI server")
            # Import here to avoid circular imports
            from app import app
            uvicorn.run(app, host="0.0.0.0", port=8000)
        else:
            # Default behavior: process audio with transcription attempt
            logger.info("Running audio processing with transcription attempt")
            mp3_to_json.main(skip_transcription=False, json_folder=config.JSON_FOLDER)
            
        logger.info("Operation completed successfully")
        return 0
        
    except Exception as e:
        logger.error(f"Operation failed: {e}", exc_info=True)
        return 1
    
if __name__ == "__main__":
    sys.exit(main())
