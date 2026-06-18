import tempfile
import pandas as pd
from pathlib import Path
import sys
import pytest

# Dynamically add the scripts folder relative to *this* file
scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
sys.path.append(str(scripts_dir))
import merge_datasets


@pytest.fixture
def setup_pipeline_data():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        # Create folders to simulate uri_folder structure
        sales_data_dir = tmpdir_path / "sales_data"
        weather_data_dir = tmpdir_path / "weather_data"
        calendar_data_dir = tmpdir_path / "calendar_data"
        merged_data_dir = tmpdir_path / "merged_data"

        sales_data_dir.mkdir()
        weather_data_dir.mkdir()
        calendar_data_dir.mkdir()
        merged_data_dir.mkdir()

        # Create sales data (multiple Parquet files)
        for i in range(2):
            df_sales = pd.DataFrame({
                'TransactionId': [f"T{i}_{j}" for j in range(5)],
                'ProductId': [f"P{j}" for j in range(5)],
                'SalesTimestamp': pd.date_range(start='2022-01-01', periods=5, freq='D'),
                'Quantity': [1]*5,
                'TotalSales': [100]*5,
                'date': pd.date_range(start='2022-01-01', periods=5, freq='D')
            })
            file_path = sales_data_dir / f"sales_{i}.parquet"
            df_sales.to_parquet(file_path, index=False)

        # Create weather data (single Parquet file)
        df_weather = pd.DataFrame({
            'date': pd.date_range(start='2022-01-01', periods=5, freq='D'),
            'temperature': [20 + i for i in range(5)]
        })
        df_weather.to_parquet(weather_data_dir / "weather.parquet", index=False)

        # Create calendar data (single Parquet file)
        df_calendar = pd.DataFrame({
            'date': pd.date_range(start='2022-01-01', periods=5, freq='D'),
            'primary_type': ['Holiday'] * 5
        })
        df_calendar.to_parquet(calendar_data_dir / "calendar.parquet", index=False)

        yield {
            'sales_data': sales_data_dir,
            'weather_data': weather_data_dir,
            'calendar_data': calendar_data_dir,
            'merged_data': merged_data_dir
        }


def test_pipeline_merge_flow(setup_pipeline_data, monkeypatch):
    paths = setup_pipeline_data

    # Mock sys.argv to simulate running merge_datasets.py from CLI
    monkeypatch.setattr(sys, 'argv', [
        'merge_datasets.py',
        '--sales_data', str(paths['sales_data']),
        '--weather_data', str(paths['weather_data']),
        '--calendar_data', str(paths['calendar_data']),
        '--merged_data', str(paths['merged_data'])
    ])

    # Run the main merge script
    merge_datasets.main()

    # Validate output
    merged_file = paths['merged_data'] / "merged_dataset.parquet"
    assert merged_file.exists(), "Merged dataset Parquet file was not created"

    print("Merged Parquet exists. Now inspecting...")

    df = pd.read_parquet(merged_file)
    print(f"Columns in merged dataset: {list(df.columns)}")
    print(f"Sample rows:\n{df.head()}")

    if 'temperature' not in df.columns:
        print("Temperature column is missing from the merged data!")
        # Check if weather columns were renamed (e.g., due to overlapping column names)
        overlapping_cols = [col for col in df.columns if 'temperature' in col]
        print(f"Did we find any similar columns? {overlapping_cols}")
        print(f"Unique columns: {df.columns.unique().tolist()}")

    # Basic checks
    assert not df.empty, "Merged dataset is empty"
    assert 'TransactionId' in df.columns, "Missing expected 'TransactionId' column"
    assert 'temperature' in df.columns, "Missing expected 'temperature' column"
    assert 'primary_type' in df.columns, "Missing expected 'primary_type' column"

    mltable_file = paths['merged_data'] / "MLTable"
    if mltable_file.exists():
        print("MLTable metadata file found.")
    else:
        print("No MLTable metadata file found (expected if you skipped it).")
