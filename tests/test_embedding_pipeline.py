from unittest.mock import MagicMock, patch

import pandas as pd

from embedding_pipeline import main


def test_main_function():
    """Test main function."""
    # Mocking config and providers
    with (
        patch("embedding_pipeline.EmbeddingProvider") as mock_provider_class,
        patch("embedding_pipeline.pd.DataFrame.from_records") as mock_from_records,
        patch("embedding_pipeline.joblib.dump") as mock_joblib_dump,
        patch("embedding_pipeline.process_json_files") as mock_process_json_files,
    ):
        mock_provider_instance = MagicMock()
        mock_provider_class.return_value = mock_provider_instance

        mock_chunks = [{"text": "test"}]
        mock_process_json_files.return_value = mock_chunks

        mock_df = MagicMock(spec=pd.DataFrame)
        mock_df.__len__.return_value = 1
        mock_from_records.return_value = mock_df

        main()

        mock_provider_class.assert_called_once()
        mock_process_json_files.assert_called_once()
        mock_joblib_dump.assert_called_once()
        mock_provider_instance.close.assert_called_once()
