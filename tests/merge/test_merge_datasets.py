import pytest
import pandas as pd
import os
from pathlib import Path
import sys

from scripts import merge_datasets

def test_data_changes_strange(tmp_path):
    base_dir = Path(os.getcwd()).resolve()
    sales_data_path = base_dir / "final_project/data/processed/named-outputs/sales_processed_output"
    weather_data_path = base_dir / "final_project/data/processed/named-outputs/weather_processed_output"
    calendar_data_path = base_dir / "final_project/data/processed/named-outputs/calendar_processed_output"

    # Load data using your robust loader
    sales_df = merge_datasets.load_parquet_folder(str(sales_data_path), label="sales")
    weather_df = merge_datasets.load_parquet_folder(str(weather_data_path), label="weather")
    calendar_df = merge_datasets.load_parquet_folder(str(calendar_data_path), label="calendar")

    # Ensure 'SalesTimestamp' parsed as datetime
    sales_df['SalesTimestamp'] = pd.to_datetime(sales_df['SalesTimestamp'])
    sales_df['date'] = sales_df['SalesTimestamp'].dt.normalize()

    print("\nSales Data Summary:")
    print(f"Total rows: {sales_df.shape[0]}")
    print(f"Unique dates: {sales_df['date'].nunique()}")
    print(sales_df[['date']].head())

    print("\nWeather Data Summary:")
    print(f"Total rows: {weather_df.shape[0]}")
    print(f"Unique dates: {weather_df['date'].nunique()}")
    duplicate_weather_dates = weather_df['date'].duplicated().sum()
    print(f"Duplicate dates in weather: {duplicate_weather_dates}")
    print(weather_df.head())

    print("\nCalendar Data Summary:")
    print(f"Total rows: {calendar_df.shape[0]}")
    print(f"Unique dates: {calendar_df['date'].nunique()}")
    duplicate_calendar_dates = calendar_df['date'].duplicated().sum()
    print(f"Duplicate dates in calendar: {duplicate_calendar_dates}")
    print(calendar_df.head())

    # Assert basic sanity
    assert not sales_df.empty, "Sales data is empty"
    assert not weather_df.empty, "Weather data is empty"
    assert not calendar_df.empty, "Calendar data is empty"

    # Check column names
    print(f"\nSales columns: {list(sales_df.columns)}")
    print(f"Weather columns: {list(weather_df.columns)}")
    print(f"Calendar columns: {list(calendar_df.columns)}")

    # check for expected columns
    assert 'date' in weather_df.columns, "'date' column missing in weather"
    assert 'date' in calendar_df.columns, "'date' column missing in calendar"

    

def test_merge_real_data(monkeypatch, tmp_path):
    # Setup paths relative to project root
    base_dir = Path(os.getcwd()).resolve()
    sales_data_path = base_dir / "final_project/data/processed/named-outputs/sales_processed_output"
    weather_data_path = base_dir / "final_project/data/processed/named-outputs/weather_processed_output"
    calendar_data_path = base_dir / "final_project/data/processed/named-outputs/calendar_processed_output"
    merged_data_path = tmp_path / "merged_data_output"

    # Checks to ensure data exists
    assert sales_data_path.exists(), f"Sales data folder not found: {sales_data_path}"
    assert weather_data_path.exists(), f"Weather data folder not found: {weather_data_path}"
    assert calendar_data_path.exists(), f"Calendar data folder not found: {calendar_data_path}"

    # Simulate CLI arguments
    monkeypatch.setattr(sys, 'argv', [
        'merge_datasets.py',
        '--sales_data', str(sales_data_path),
        '--weather_data', str(weather_data_path),
        '--calendar_data', str(calendar_data_path),
        '--merged_data', str(merged_data_path)
    ])

    # Run the merge script
    merge_datasets.main()

    # Check output
    merged_file = merged_data_path / "merged_dataset.parquet"
    assert merged_file.exists(), "Merged dataset was not created."

    df_merged = pd.read_parquet(merged_file)
    print("\nMerged Dataset Preview:")
    print(df_merged.head())
    print(f"Merged rows: {df_merged.shape[0]}")
    print(f"Merged columns: {list(df_merged.columns)}")

    # Basic assertions
    assert not df_merged.empty, "Merged dataset is empty."
    assert 'date' in df_merged.columns, "'date' column missing in merged dataset."

    # Check for expected merged columns
    expected_columns = ['temperature', 'primary_type']
    for col in expected_columns:
        assert col in df_merged.columns, f"Expected column missing in merged data: {col}"

    # check nulls for merged keys
    missing_temp = df_merged['temperature'].isnull().mean()
    missing_cal = df_merged['primary_type'].isnull().mean()
    print(f"❗ Missing temperature %: {missing_temp:.2%}")
    print(f"❗ Missing calendar %: {missing_cal:.2%}")

