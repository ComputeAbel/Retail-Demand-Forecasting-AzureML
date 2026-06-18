import pytest
import pandas as pd
from pathlib import Path
import os
import sys
import mltable

# Import your actual processing function
from scripts.preprocessing import preprocess_calendar, utils 

# ----- Dummy Test with synthetic data -----
@pytest.fixture
def sample_calendar_data(tmp_path):
    # Create dummy calendar data
    data = {
        'year': [2021, 2022],
        'month': [1, 2],
        'day': [15, 20],
        'name': ['CityA', 'CityB'],
        'primary_type': ['Rain', 'Snow']
    }
    df = pd.DataFrame(data)

    # Simulate MLTable input
    input_dir = tmp_path / "raw_data"
    input_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(input_dir / "calendar.csv", index=False)

    # Create MLTable YAML file
    (input_dir / "MLTable").write_text("""
paths:
  - file: ./calendar.csv
transformations:
  - read_delimited:
      delimiter: ','
""")

    # Output directory
    output_dir = tmp_path / "processed_data"
    output_dir.mkdir(parents=True, exist_ok=True)

    return input_dir, output_dir

def test_preprocess_calendar_dummy(tmp_path, sample_calendar_data, monkeypatch):
    input_dir, output_dir = sample_calendar_data

    # Mock sys.argv as if running via CLI
    test_args = [
        "preprocess_calendar.py",
        "--raw_data", str(input_dir),
        "--processed_data", str(output_dir),
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    # Run the function
    preprocess_calendar.main()

    # Assert the output exists and inspect
    output_file = output_dir / "processed_calendar.parquet"
    assert output_file.exists(), "Processed file not created."

    df = pd.read_parquet(output_file)
    print("\n✅ Dummy Test - Output Preview:")
    print(df.head())

    assert 'date' in df.columns
    assert 'covid' in df.columns
    assert not df.empty

# ----- Real Data Test using your local calendar MLTable folder -----
def test_preprocess_calendar_real(monkeypatch, tmp_path):
    # Path to your actual MLTable data
    print(os.getcwd())
    base_dir = os.getcwd()
    raw_data_path = os.path.join(base_dir, "final_project/data/raw/calendar")

    # Temporary output path
    processed_data_path = tmp_path / "processed_calendar_output"
    processed_data_path.mkdir(parents=True, exist_ok=True)

    # Inspect real input data
    table = mltable.load(raw_data_path)
    df_before = table.to_pandas_dataframe()
    print("\nReal Input Data Preview:")
    print(df_before.head())
    print(f"Columns: {list(df_before.columns)}")
    print(f"Input Rows: {df_before.shape}")

    # Mock arguments
    test_args = [
        "preprocess_calendar.py",
        "--raw_data", str(raw_data_path),
        "--processed_data", str(processed_data_path),
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    # Run your script
    preprocess_calendar.main()

    # Inspect output structure
    print("\nOutput Folder Structure:")
    for root, dirs, files in os.walk(processed_data_path):
        level = root.replace(str(processed_data_path), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{Path(root).name}/")
        for f in files:
            print(f"{indent}  {f}")

    # Load and inspect the result
    output_file = processed_data_path / "processed_calendar.parquet"
    assert output_file.exists(), "Processed file does not exist."

    df_after = pd.read_parquet(output_file)
    print("\nReal Test - Output Preview:")
    print(df_after.head())
    print(f"Columns: {list(df_after.columns)}")
    print(f"Output Rows: {df_after.shape[0]}")

    # Validate columns
    assert 'date' in df_after.columns
    assert not df_after.empty

def test_path_problems(tmp_path):
    print("--------------TESTIING!!!!!----------")
    print("--------------TESTIING!!!!!----------")
    print("--------------TESTIING!!!!!----------")
    print(os.getcwd())
    base_dir = os.getcwd()
    input_dir = os.path.join(base_dir, "final_project/data/raw/calendar")
    print(input_dir)
