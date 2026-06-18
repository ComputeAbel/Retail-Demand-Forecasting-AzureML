import pandas as pd
import logging
import utils
import os
import uuid
from pathlib import Path

def init():
    utils.setup_logger()
    logging.info("Initialization complete.")

def run(mini_batch: pd.DataFrame):
    if mini_batch is None or mini_batch.empty:
        logging.warning("Received empty mini_batch!")
        return []

    try:
        logging.info(f"Processing mini_batch with shape: {mini_batch.shape}")
        utils.validate_schema(
            mini_batch,
            required_columns=['TransactionId', 'ProductId', 'SalesTimestamp'],
            file_name="mini_batch"
        )
        df_cleaned = clean_sales_data(mini_batch)

        if df_cleaned.empty:
            logging.warning("No valid rows after cleaning in mini_batch.")
            return []

        logging.info(f"Cleaned mini_batch shape: {df_cleaned.shape}")
        logging.info(f"Sample of cleaned mini_batch:\n{df_cleaned.head()}")

        output_dir_env = os.environ.get("AZURE_ML_OUTPUT_processed_data")
        if not output_dir_env:
            logging.error("AZURE_ML_OUTPUT_processed_data environment variable is missing!")
            return []

        output_dir = Path(output_dir_env)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{uuid.uuid4()}.parquet"
        df_cleaned.to_parquet(
            output_file,
            index=False,
            engine="pyarrow",
            coerce_timestamps="us"
        )
        logging.info(f"Saved cleaned data to {output_file}")

        return [str(output_file)]

    except Exception as e:
        logging.error(f"Error processing mini_batch: {e}")
        return []


def clean_sales_data(df):
    logging.info("Cleaning sales data...")

    df = df.dropna(subset=['TransactionId', 'ProductId', 'SalesTimestamp'])
    df['SalesTimestamp'] = pd.to_datetime(df['SalesTimestamp'], errors='coerce')
    df = df.dropna(subset=['SalesTimestamp'])

    df['SalesYear'] = df['SalesTimestamp'].dt.year
    df['SalesQuarter'] = df['SalesTimestamp'].dt.quarter
    df['SalesMonth'] = df['SalesTimestamp'].dt.month


    df['Quantity'] = df['Quantity'].clip(lower=0)
    df['TotalSales'] = df['TotalSales'].clip(lower=0)
    df['Discounted'] = df['Discounted'].fillna(0).astype(int)

    if 'LineNum' in df.columns:
        df = df[df['LineNum'] >= 0]

    for col in ['Store', 'StoreType', 'StoreLocation', 'Level1', 'Level2', 'Level3', 'Level4']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()

    logging.info(f"Cleaned DataFrame shape: {df.shape}")
    return df
