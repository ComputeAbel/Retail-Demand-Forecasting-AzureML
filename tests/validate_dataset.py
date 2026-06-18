import pandas as pd
import argparse
from pathlib import Path

def validate_dataset(parquet_file, expected_columns=None, key_column="RowId", timestamp_column="SalesTimestamp"):
    print(f"Loading dataset from: {parquet_file}")
    df = pd.read_parquet(parquet_file)
    print(f"Dataset loaded. Shape: {df.shape}")

    # Check key column exists
    assert key_column in df.columns, f"'{key_column}' column is missing!"
    print(f"'{key_column}' column exists.")

    # Check key column uniqueness
    unique_rows = df[key_column].nunique()
    total_rows = len(df)
    print(f"Unique {key_column}: {unique_rows} vs Total Rows: {total_rows}")
    assert unique_rows == total_rows, f"{key_column} is not unique! Possible row explosion."

    # Check timestamp column exists
    assert timestamp_column in df.columns, f"'{timestamp_column}' column missing!"
    df[timestamp_column] = pd.to_datetime(df[timestamp_column], errors='coerce')
    assert df[timestamp_column].notnull().all(), f"Null or invalid '{timestamp_column}' detected!"
    print(f"'{timestamp_column}' column is valid and all values are parseable datetime.")

    # check for lingering 'date' column
    if 'date' in df.columns:
        print("⚠ Warning: 'date' column still exists. You may want to drop it post-merge.")

    # schema inspection
    print(f"Columns present: {list(df.columns)}")
    print(df.head())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parquet_file', type=str, required=True, help='Path to your merged or processed parquet file')
    args = parser.parse_args()

    expected_columns = ['RowId', 'SalesTimestamp']
    validate_dataset(args.parquet_file, expected_columns=expected_columns)

if __name__ == "__main__":
    main()
