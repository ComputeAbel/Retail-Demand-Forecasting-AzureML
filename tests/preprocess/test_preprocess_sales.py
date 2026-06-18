import pytest
import pandas as pd
import os
from pathlib import Path
import uuid
import mltable
from scripts.preprocessing import preprocess_sales_parallel

def test_preprocess_sales_parallel_real(tmp_path, monkeypatch):
    # Path to your real MLTable sales data
    base_dir = Path(__file__).resolve().parents[2]
    raw_data_path = base_dir / "final_project/data/raw/sales"
    assert raw_data_path.exists(), f"MLTable folder not found: {raw_data_path}"
    assert (raw_data_path / "MLTable").exists(), f"MLTable YAML missing inside: {raw_data_path}"

    # Load and inspect input data
    import mltable
    table = mltable.load(str(raw_data_path))
    df_before = table.to_pandas_dataframe()
    print("\nInput Data Preview:")
    print(df_before.head())
    print(f"Columns: {list(df_before.columns)}")
    input_rows = df_before.shape[0]
    print(f"Input Rows: {input_rows}")

    # Prepare output directory and simulate AzureML env var
    processed_data_path = tmp_path / "processed_sales_output"
    processed_data_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AZURE_ML_OUTPUT_processed_data", str(processed_data_path))

    # Take a sample mini-batch (simulate AzureML parallel batch call)
    mini_batch = df_before.sample(min(100, len(df_before)), random_state=42)  # take sample if big

    # Call your run function directly with mini_batch
    preprocess_sales_parallel.init()  # optional init logger
    preprocess_sales_parallel.run(mini_batch)

    # Verify that some parquet files were created in output folder
    parquet_files = list(processed_data_path.glob("*.parquet"))
    assert parquet_files, "No output parquet files found!"

    # Inspect the first output file
    df_after = pd.read_parquet(parquet_files[0])
    print("\nOutput Data Preview:")
    print(df_after.head())
    print(f"Columns: {list(df_after.columns)}")
    print(f"Output Rows: {df_after.shape[0]}")


    # Expected sales columns after cleaning
    needed = [
        'TransactionId', 'ProductId', 'SalesTimestamp', 'Quantity', 'TotalSales',
        'SalesYear', 'SalesQuarter', 'SalesMonth', 'Discounted'
    ]
    for col in needed:
        assert col in df_after.columns, f"Missing expected column: {col}"

    assert not df_after.empty, "Output DataFrame is empty"


def test_preprocess_sales_parallel_full_dataset(tmp_path, monkeypatch):
    # Path to your real MLTable sales data
    base_dir = Path(__file__).resolve().parents[2]
    raw_data_path = base_dir / "final_project/data/raw/sales"
    assert raw_data_path.exists(), f"MLTable folder not found: {raw_data_path}"
    assert (raw_data_path / "MLTable").exists(), f"MLTable YAML missing inside: {raw_data_path}"

    # Load full dataset
    table = mltable.load(str(raw_data_path))
    df_full = table.to_pandas_dataframe()
    print("\nFull Input Data Preview:")
    print(df_full.head())
    input_rows = df_full.shape[0]
    print(f"Total input rows: {input_rows}")

    # Prepare output directory and simulate AzureML env var
    processed_data_path = tmp_path / "processed_sales_output"
    processed_data_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AZURE_ML_OUTPUT_processed_data", str(processed_data_path))

    # Split into mini-batches (e.g. 100,000 rows per batch)
    batch_size = 100_000
    batches = [df_full.iloc[i:i+batch_size] for i in range(0, input_rows, batch_size)]
    print(f"Total batches to process: {len(batches)}")

    # Run processing on each mini-batch
    preprocess_sales_parallel.init()
    for idx, mini_batch in enumerate(batches):
        print(f"\nProcessing batch {idx+1}/{len(batches)} with {mini_batch.shape[0]} rows")
        preprocess_sales_parallel.run(mini_batch)

    # Combine all output Parquet files
    parquet_files = list(processed_data_path.glob("*.parquet"))
    assert parquet_files, "No output parquet files found!"

    df_list = [pd.read_parquet(f) for f in parquet_files]
    df_after_combined = pd.concat(df_list, ignore_index=True)
    output_rows = df_after_combined.shape[0]

    # Load full dataset
    print("\nFull Input Data Preview:")
    print(df_after_combined.head())
    print(f"Total input rows: {output_rows}")
    
    # Compare
    removed_rows = input_rows - output_rows
    print(f"\nCombined output rows: {output_rows}")
    print(f"❗ Total rows removed during processing: {removed_rows}")
    print(f"❗ Reduction percentage: {removed_rows / input_rows * 100:.2f}%")

    # Assertions
    assert output_rows < input_rows, "No rows were removed during cleaning!"
    needed = [
        'TransactionId', 'ProductId', 'SalesTimestamp', 'Quantity', 'TotalSales',
        'SalesYear', 'SalesQuarter', 'SalesMonth', 'Discounted'
    ]
    for col in needed:
        assert col in df_after_combined.columns, f"Missing expected column: {col}"

    assert not df_after_combined.empty, "Output DataFrame is empty"
