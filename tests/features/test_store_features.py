import os
import sys
import pytest
from pathlib import Path
from scripts.transformation import transform_store
from tests.conftest import assert_store_transformer_output

def test_transform_store_real_script(monkeypatch, tmp_path, spark):
    base_dir = Path(os.getcwd())
    sales_data_path = base_dir / "final_project/data/test"
    transformed_data_path = tmp_path / "transformed_store_output"

    assert sales_data_path.exists(), f"Test data not found at {sales_data_path}"

    # Patch CLI arguments safely
    monkeypatch.setattr(sys, 'argv', [
        'transform_store.py',
        '--input_data', str(sales_data_path),
        '--output_path', str(transformed_data_path)
    ])

    # Call main function
    transform_store.main()

    # Load and validate
    output_data_folder = transformed_data_path / "data"
    assert output_data_folder.exists(), "Output folder was not created."

    parquet_files = list(output_data_folder.glob("*.parquet"))
    assert parquet_files, "No parquet files generated."

    df_original = spark.read.parquet(str(sales_data_path.glob("*.parquet").__next__()))
    df_transformed = spark.read.parquet(str(parquet_files[0]))

    # Use the shared helper from conftest
    assert_store_transformer_output(df_original, df_transformed)
