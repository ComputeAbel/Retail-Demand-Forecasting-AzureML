import argparse
import pandas as pd
from pathlib import Path
import logging
import glob
import os
import textwrap
from preprocessing import utils


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sales_data', help='Path to processed sales data folder')
    parser.add_argument('--weather_data', help='Path to processed weather data folder')
    parser.add_argument('--calendar_data', help='Path to processed calendar data folder')
    parser.add_argument('--merged_data', help='Output directory for merged dataset')
    return parser.parse_args()


def load_parquet_folder(folder_path, label):
    parquet_files = glob.glob(os.path.join(folder_path, "*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found in {folder_path}")

    if len(parquet_files) == 1:
        logging.info(f"Only one Parquet file found for {label}, reading directly.")
        df = pd.read_parquet(parquet_files[0])
    else:
        logging.info(f"{len(parquet_files)} Parquet files found for {label}, concatenating all.")
        dfs = [pd.read_parquet(file) for file in parquet_files]
        df = pd.concat(dfs, ignore_index=True)
    
    logging.info(f"{label.capitalize()} data loaded shape: {df.shape}")
    return df

def safe_merge_sales_weather_calendar(sales_df, weather_df, calendar_df):
    # Defensive checks
    assert 'RowId' in sales_df.columns, "Sales data missing 'RowId'!"
    assert sales_df['RowId'].is_unique, "Sales 'RowId' is not unique before merge!"

    # Ensure consistent timestamp parsing and normalize date
    sales_df["SalesTimestamp"] = pd.to_datetime(sales_df["SalesTimestamp"], errors='coerce')
    sales_df["date"] = sales_df["SalesTimestamp"].dt.normalize()

    # Validate weather & calendar uniqueness on 'date'
    assert weather_df['date'].is_unique, "Weather data has duplicate 'date' values!"
    assert calendar_df['date'].is_unique, "Calendar data has duplicate 'date' values!"

    # Merge safely
    merged_df = pd.merge(sales_df, weather_df, on="date", how="left", suffixes=('', '_weather'))
    logging.info(f"After merging sales + weather: {merged_df.shape}")

    merged_df = pd.merge(merged_df, calendar_df, on="date", how="left", suffixes=('', '_calendar'))
    logging.info(f"Final merged shape: {merged_df.shape}")

    # Validate post-merge row integrity
    if 'RowId' not in merged_df.columns:
        logging.error("'RowId' is missing after merge! Failing the job.")
        raise ValueError("'RowId' is missing after merge!")

    if not merged_df['RowId'].is_unique:
        logging.error(f"RowId is not unique after merge! Unique: {merged_df['RowId'].nunique()} vs total: {len(merged_df)}")
        raise ValueError("RowId is not unique after merge! Possible row explosion.")

    # Drop 'date' column (SalesTimestamp remains)
    merged_df = merged_df.drop(columns=['date'])
    logging.info("Dropped 'date' column after safe merge. Using 'SalesTimestamp' for all date info.")

    return merged_df

def main():
    args = parse_args()
    output_path = Path(args.merged_data)
    output_path.mkdir(parents=True, exist_ok=True)

    utils.setup_logger()

    sales_df = load_parquet_folder(args.sales_data, label="sales")
    weather_df = load_parquet_folder(args.weather_data, label="weather")
    calendar_df = load_parquet_folder(args.calendar_data, label="calendar")
    
    merged_df = safe_merge_sales_weather_calendar(sales_df, weather_df, calendar_df)

    # Save final merged dataset
    output_file = output_path / "merged_dataset.parquet"
    merged_df.to_parquet(output_file, index=False, engine="pyarrow", coerce_timestamps="us")
    logging.info(f"Merged dataset saved to: {output_file}")

    # Write MLTable
    mltable_content = textwrap.dedent("""\
        $schema: https://azuremlschemas.azureedge.net/latest/MLTable.schema.json
        type: mltable
        paths:
          - file: ./merged_dataset.parquet
        transformations:
          - read_parquet:
              include_path_column: false
    """)
    (output_path / "MLTable").write_text(mltable_content.strip())
    logging.info(f"MLTable metadata created at: {output_path / 'MLTable'}")


if __name__ == "__main__":
    main()
