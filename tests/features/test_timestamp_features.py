import os
import sys
import pytest
from pathlib import Path
from pyspark.sql import functions as F
from scripts.transformation import transform_timestamp  # adjust to your actual script
from tests.conftest import assert_timestamp_transformer_output, assert_common_transformer_output, load_all_parquet


def test_transform_timestamp_real_script(monkeypatch, tmp_path, spark):
    base_dir = Path(os.getcwd())
    test_data_path = base_dir / "final_project/data/test/sales_data"
    transformed_data_path = tmp_path / "transformed_timestamp_output"

    assert test_data_path.exists(), f"Test data not found at {test_data_path}"

    # Patch CLI arguments
    monkeypatch.setattr(sys, 'argv', [
        'transform_timestamp.py',
        '--input_data', str(test_data_path),
        '--output_path', str(transformed_data_path)
    ])

    # Call the script
    transform_timestamp.main()

    # Validate output folder and files
    output_data_folder = transformed_data_path / "data"
    assert output_data_folder.exists(), "Output folder was not created."
    parquet_files = list(output_data_folder.glob("*.parquet"))
    assert parquet_files, "No parquet files generated."

    df_original = load_all_parquet(spark, test_data_path)
    df_transformed = spark.read.parquet(str(parquet_files[0]))

    # Use the shared helper from conftest
    assert_timestamp_transformer_output(df_original, df_transformed)
    assert_common_transformer_output(df_original, df_transformed, timestamp_col=None)
