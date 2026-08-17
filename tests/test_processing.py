import json
from unittest.mock import MagicMock, mock_open

import numpy as np
import pandas as pd

from embedding_pipeline import process_json_files
from mp3_to_json import make_dummy_transcript, process_audios
from process_incoming import build_context, build_prompt, main, retrieve_context
from process_videos_to_mp3 import convert_videos_to_mp3

# --- Tests for process_videos_to_mp3.py ---


def test_convert_videos_to_mp3_invalid_filename(tmp_path, mocker):
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    invalid_file = video_dir / "invalid_file.mp4"
    invalid_file.write_text("dummy content")
    mock_run = mocker.patch("subprocess.run")
    audio_dir = tmp_path / "audios"
    convert_videos_to_mp3(str(video_dir), str(audio_dir))
    mock_run.assert_not_called()


def test_convert_videos_to_mp3_valid_filename(tmp_path, mocker):
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    valid_file = video_dir / "My Awesome Video Python Tutorial - Day 5.mp4"
    valid_file.write_text("dummy content")
    mock_run = mocker.patch("subprocess.run")
    audio_dir = tmp_path / "audios"
    convert_videos_to_mp3(str(video_dir), str(audio_dir))
    assert mock_run.called
    args, kwargs = mock_run.call_args
    # Check if output filename is clean: My_Awesome_Video_5.mp3
    assert "My_Awesome_Video_5.mp3" in args[0][-1]


# --- Tests for mp3_to_json.py ---


def test_make_dummy_transcript():
    dummy = make_dummy_transcript()
    assert dummy["text"] == "[transcription unavailable]"
    assert dummy["segments"][0]["text"] == "[transcription unavailable]"


def test_process_audios_dummy(tmp_path, mocker):
    audio_dir = tmp_path / "audios"
    audio_dir.mkdir()
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    audio_file = audio_dir / "My_Video_1.mp3"
    audio_file.write_text("dummy audio")
    mocker.patch("mp3_to_json.transcribe_with_whisper", return_value=None)
    mocker.patch("os.listdir", return_value=["My_Video_1.mp3"])
    process_audios(skip_transcription=True, json_folder=str(json_dir))
    expected_json = json_dir / "My_Video_1.json"
    assert expected_json.exists()
    with open(expected_json) as f:
        data = json.load(f)
    assert data["video_title"] == "My"
    assert data["video_number"] == "Video_1"


def test_process_audios_missing_chunks(tmp_path, mocker):
    audio_dir = tmp_path / "audios"
    audio_dir.mkdir()
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    audio_file = audio_dir / "My_Video_1.mp3"
    audio_file.write_text("dummy audio")
    mocker.patch("os.listdir", return_value=["My_Video_1.mp3"])
    mocker.patch(
        "mp3_to_json.transcribe_with_whisper", return_value={"text": "", "segments": []}
    )
    process_audios(skip_transcription=True, json_folder=str(json_dir))
    expected_json = json_dir / "My_Video_1.json"
    assert expected_json.exists()


# --- Tests for embedding_pipeline.py ---


def test_process_json_files_valid(tmp_path, mocker):
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    json_file = json_dir / "lecture.json"
    content = {
        "video_title": "Test Video",
        "video_number": 1,
        "chunks": [
            {"text": "chunk 1", "start": 0, "end": 10},
            {"text": "chunk 2", "start": 10, "end": 20},
        ],
    }
    json_file.write_text(json.dumps(content))
    mock_provider = MagicMock()
    mock_provider.embed.return_value = [[0.1, 0.2], [0.3, 0.4]]
    chunks = process_json_files(str(json_dir), mock_provider)
    assert len(chunks) == 2
    assert chunks[0]["text"] == "chunk 1"
    assert chunks[0]["embedding"] == [0.1, 0.2]
    assert chunks[0]["video_title"] == "Test Video"


def test_process_json_files_invalid_keys(tmp_path, mocker):
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    json_file = json_dir / "invalid.json"
    json_file.write_text(json.dumps({"title": "No chunks here"}))
    mock_provider = MagicMock()
    chunks = process_json_files(str(json_dir), mock_provider)
    assert len(chunks) == 0


def test_process_json_files_missing_text_key(tmp_path, mocker):
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    json_file = json_dir / "partial.json"
    content = {
        "video_title": "Test Video",
        "video_number": 1,
        "chunks": [
            {"text": "chunk 1", "start": 0, "end": 10},
            {"start": 10, "end": 20},
        ],
    }
    json_file.write_text(json.dumps(content))
    mock_provider = MagicMock()
    mock_provider.embed.return_value = [[0.1, 0.2], [0.3, 0.4]]
    chunks = process_json_files(str(json_dir), mock_provider)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "chunk 1"


# --- Tests for process_incoming.py ---


def test_retrieve_context(mocker):
    df = pd.DataFrame(
        [
            {
                "embedding": [1.0, 0.0],
                "text": "t1",
                "title": "v1",
                "number": 1,
                "start": 0,
                "end": 5,
                "chunk_id": 1,
            },
            {
                "embedding": [0.0, 1.0],
                "text": "t2",
                "title": "v2",
                "number": 2,
                "start": 5,
                "end": 10,
                "chunk_id": 2,
            },
            {
                "embedding": [0.5, 0.5],
                "text": "t3",
                "title": "v3",
                "number": 3,
                "start": 10,
                "end": 15,
                "chunk_id": 3,
            },
        ]
    )
    df["embedding"] = df["embedding"].apply(lambda x: np.array(x))
    query_embedding = [1.0, 0.1]
    results = retrieve_context(df, query_embedding)
    assert len(results) == 3
    assert results.iloc[0]["text"] == "t1"


def test_build_context():
    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "title": "Video 1",
                "number": 1,
                "text": "Hello world",
                "start": 10,
                "end": 20,
                "chunk_id": 1,
            }
        ]
    )
    context = build_context(df)
    assert "Video 1 (Video 1)" in context
    assert "Hello world" in context
    assert "0:10" in context
    assert "0:20" in context


def test_build_prompt():
    context = (
        "Lecture: Video 1 (Video 1)\nTimestamp: 00:10 - 00:20\nContent: Hello world"
    )
    question = "What is the content?"
    prompt = build_prompt(context, question)
    assert "Hello world" in prompt
    assert "What is the content?" in prompt
    assert "Lecture: Video 1" in prompt


def test_process_incoming_happy_path(mocker):
    df = pd.DataFrame(
        [
            {
                "embedding": [0.1, 0.1],
                "text": "t1",
                "title": "v1",
                "number": 1,
                "start": 0,
                "end": 5,
                "chunk_id": 1,
            },
            {
                "embedding": [0.2, 0.2],
                "text": "t2",
                "title": "v2",
                "number": 2,
                "start": 5,
                "end": 10,
                "chunk_id": 2,
            },
            {
                "embedding": [0.3, 0.3],
                "text": "t3",
                "title": "v3",
                "number": 3,
                "start": 10,
                "end": 15,
                "chunk_id": 3,
            },
        ]
    )
    df["embedding"] = df["embedding"].apply(lambda x: np.array(x))

    mocker.patch("joblib.load", return_value=df)
    mock_emb_provider = MagicMock()
    mock_emb_provider.embed.return_value = [[0.1, 0.1]]
    mocker.patch("process_incoming.EmbeddingProvider", return_value=mock_emb_provider)
    mock_llm_provider = MagicMock()
    mock_llm_provider.generate.return_value = "Generated response"
    mocker.patch("process_incoming.LLMProvider", return_value=mock_llm_provider)
    mocker.patch("builtins.input", return_value="How is it?")
    mocker.patch("builtins.print")
    mocker.patch("builtins.open", mock_open())

    main()

    mock_llm_provider.generate.assert_called_once()
