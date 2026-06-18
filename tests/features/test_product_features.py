import os
import sys
import pytest
from pathlib import Path
from scripts.transformation import transform_product
from tests.conftest import assert_product_transformer_output, assert_common_transformer_output


def test_transform_product_real_script(monkeypatch, tmp_path, spark):
    base_dir = Path(os.getcwd())
    test_data_path = base_dir / "final_project/data/test"
    transformed_data_path = tmp_path / "transformed_product_output"

    assert test_data_path.exists(), f"Test data not found at {test_data_path}"

    # Patch CLI arguments safely
    monkeypatch.setattr(sys, 'argv', [
        'transform_product.py',
        '--input_data', str(test_data_path),
        '--output_path', str(transformed_data_path)
    ])

    # Call main function
    transform_product.main()

    # Validate output folder
    output_data_folder = transformed_data_path / "data"
    assert output_data_folder.exists(), "Output folder was not created."

    parquet_files = list(output_data_folder.glob("*.parquet"))
    assert parquet_files, "No parquet files generated."

    df_original = spark.read.parquet(str(test_data_path.glob("*.parquet").__next__()))
    df_transformed = spark.read.parquet(str(parquet_files[0]))

    # Use the shared helper from conftest
    assert_common_transformer_output(df_original, df_transformed, timestamp_col="SalesTimestamp")
    assert_product_transformer_output(df_original, df_transformed)
