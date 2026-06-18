import pytest
import pandas as pd
from pathlib import Path
import os
import sys
import mltable

from scripts.preprocessing import preprocess_weather

def test_preprocess_weather_real(monkeypatch, tmp_path):
    # Use your real weather MLTable folder
    base_dir = Path(__file__).resolve().parents[2]  # go up to project root (HPC/MLAzure)
    raw_data_path = base_dir / "final_project/data/raw/weather"
    assert raw_data_path.exists(), f"MLTable folder not found: {raw_data_path}"
    assert (raw_data_path / "MLTable").exists(), f"MLTable YAML missing inside: {raw_data_path}"

    # Temporary output directory
    processed_data_path = tmp_path / "processed_weather_output"
    processed_data_path.mkdir(parents=True, exist_ok=True)

    # Load and inspect input MLTable data
    table = mltable.load(str(raw_data_path))
    df_before = table.to_pandas_dataframe()
    print("\nInput Data Preview:")
    print(df_before.head())
    print(f"Columns: {list(df_before.columns)}")
    print(f"Input Rows: {df_before.shape[0]}")

    # Simulate CLI arguments
    test_args = [
        "preprocess_weather.py",
        "--raw_data", str(raw_data_path),
        "--processed_data", str(processed_data_path),
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    # Run your weather processing script
    preprocess_weather.main()

    # Verify output directory and file
    print("\nOutput directory contents:")
    for root, dirs, files in os.walk(processed_data_path):
        level = root.replace(str(processed_data_path), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{Path(root).name}/")
        for f in files:
            print(f"{indent}  {f}")

    output_file = processed_data_path / "processed_weather.parquet"
    assert output_file.exists(), "Processed weather file does not exist."

    # Load and inspect output Parquet
    df_after = pd.read_parquet(output_file)
    print("\nOutput Data Preview:")
    print(df_after.head())
    print(f"Columns: {list(df_after.columns)}")
    print(f"Output Rows: {df_after.shape[0]}")

    # Expected columns
    needed = [
        "date",
        "temp_min_C", "temp_max_C", "temp_afternoon_C", "temp_morning_C", "temp_evening_C", "temp_night_C",
        "humidity_afternoon_%", "cloud_cover_afternoon_%", "pressure_afternoon_hPa",
        "precipitation_total_mm", "wind_max_speed_mps", "wind_max_direction_deg"
    ]

    for col in needed:
        assert col in df_after.columns, f"Missing expected column: {col}"

    assert not df_after.empty, "Output DataFrame is empty"
