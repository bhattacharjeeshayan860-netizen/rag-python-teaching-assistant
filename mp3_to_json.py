import json
import os
import sys
from typing import Any, cast

# Try to import config, fallback to defaults if not available
try:
    from config import config

    JSON_FOLDER = getattr(config, "JSON_FOLDER", "json")
except ImportError:
    JSON_FOLDER = "json"

# Ensure JSON folder exists
os.makedirs(JSON_FOLDER, exist_ok=True)


def transcribe_with_whisper(audio_path: str) -> dict[str, Any] | None:
    """Try to transcribe using whisper if available, otherwise return None."""
    try:
        import torch
        import whisper
    except Exception:
        return None

    try:
        model = whisper.load_model(
            "medium", device="cuda" if torch.cuda.is_available() else "cpu"
        )
        result = model.transcribe(
            audio=audio_path, language="hi", task="translate", word_timestamps=False
        )
        # clear GPU if used
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return cast(dict[str, Any], result)
    except Exception:
        return None


def make_dummy_transcript() -> dict[str, Any]:
    """Return a simple dummy transcript structure so downstream code can run."""
    return {
        "text": "[transcription unavailable]",
        "segments": [{"start": 0, "end": 0, "text": "[transcription unavailable]"}],
    }


def process_audios(
    skip_transcription: bool = False, json_folder: str | None = None
) -> None:
    """Process audio files and generate JSON transcripts.

    Args:
        skip_transcription: If True, skip Whisper and use dummy transcripts
        json_folder: Directory to save JSON files (defaults to JSON_FOLDER constant)
    """
    if json_folder is None:
        json_folder = JSON_FOLDER

    # Ensure output directory exists
    os.makedirs(json_folder, exist_ok=True)

    audios = os.listdir("audios")

    for audio in audios:
        if not audio.endswith(".mp3"):
            continue

        if "_" not in audio:
            continue

        print(f"Started processing file: {audio}")

        base_audio = audio[:-4]
        title, number = base_audio.split("_", 1)

        print("Video Number:", number)
        print("Title:", title)

        result = None

        if not skip_transcription:
            result = transcribe_with_whisper(f"audios/{audio}")

        if result is None:
            print(
                "Warning: Whisper not available or transcription failed — "
                "using dummy transcript."
            )
            result = make_dummy_transcript()

        # Merge segments into ~25 second chunks
        chunks = []
        current_text = ""
        start_time = None
        end_time = None

        for segment in result.get("segments", []):
            if start_time is None:
                start_time = segment.get("start", 0)

            current_text += segment.get("text", "").strip() + " "
            end_time = segment.get("end", 0)

            if end_time - (start_time or 0) >= 25:
                chunks.append(
                    {
                        "number": number,
                        "title": title,
                        "start": start_time,
                        "end": end_time,
                        "text": current_text.strip(),
                    }
                )
                current_text = ""
                start_time = None
                end_time = None

        if current_text:
            chunks.append(
                {
                    "number": number,
                    "title": title,
                    "start": start_time,
                    "end": end_time,
                    "text": current_text.strip(),
                }
            )

        chunk_meta_data = {
            "video_title": title,
            "video_number": number,
            "chunks": chunks,
            "full_text": result.get("text", ""),
        }

        with open(f"{json_folder}/{base_audio}.json", "w", encoding="utf-8") as f:
            json.dump(chunk_meta_data, f, indent=4, ensure_ascii=False)

    print("All files processed (some transcriptions may be dummy).")


def main(skip_transcription: bool = False, json_folder: str | None = None) -> None:
    """Main function for CLI usage.

    Args:
        skip_transcription: If True, skip Whisper and use dummy transcripts
        json_folder: Directory to save JSON files (defaults to JSON_FOLDER constant)
    """
    process_audios(skip_transcription=skip_transcription, json_folder=json_folder)


if __name__ == "__main__":
    skip = "--skip-transcription" in sys.argv
    process_audios(skip_transcription=skip)
