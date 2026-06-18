import pandas as pd
from pathlib import Path
import logging
import utils
import mltable

def clean_sales_data(df):
    logging.info("Cleaning sales data...")

    # Drop rows missing key identifiers
    df = df.dropna(subset=['TransactionId', 'ProductId', 'SalesTimestamp'])

    # Clip negative quantities and sales
    df['Quantity'] = df['Quantity'].clip(lower=0)
    df['TotalSales'] = df['TotalSales'].clip(lower=0)

    # Create date column for easier merge
    df['date'] = pd.to_datetime(df['SalesTimestamp'])

    # Parse timestamp
    df['SalesTimestamp'] = pd.to_datetime(df['SalesTimestamp'], errors='coerce')
    df = df.dropna(subset=['SalesTimestamp'])

    # Add year, quarter, month
    df['SalesYear'] = df['SalesTimestamp'].dt.year
    df['SalesQuarter'] = df['SalesTimestamp'].dt.quarter
    df['SalesMonth'] = df['SalesTimestamp'].dt.month

    # Standardize Discounted flag
    df['Discounted'] = df['Discounted'].fillna(0).astype(int)

    # Remove negative LineNum if present
    if 'LineNum' in df.columns:
        df = df[df['LineNum'] >= 0]

    # Clean categorical fields
    for col in ['Store', 'StoreType', 'StoreLocation', 'Level1', 'Level2', 'Level3', 'Level4']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()

    return df

def main():
    args = utils.parse_args()
    input_path = Path(args.raw_data)
    output_path = Path(args.processed_data)
    output_path.mkdir(parents=True, exist_ok=True)

    utils.setup_logger()

    try:
        logging.info(f"Loading MLTable from: {input_path}")

        # Load the entire MLTable as a DataFrame
        df = mltable.load(input_path).to_pandas_dataframe()
        logging.info(f"Loaded data shape: {df.shape}")
        logging.info(f"Original columns: {list(df.columns)}")

        # Validate schema before cleaning
        utils.validate_schema(df, required_columns=['TransactionId', 'ProductId', 'SalesTimestamp'], file_name="MLTable_asset")

        # Clean the sales data
        df_cleaned = clean_sales_data(df)
        logging.info(f"Cleaned data shape: {df_cleaned.shape}")

        # Save processed data
        output_file = output_path / "processed_sales.parquet"
        df_cleaned.to_parquet(output_file, index=False)
        logging.info(f"Saved cleaned data to: {output_file}")

    except Exception as e:
        logging.error(f"Failed to process MLTable: {e}")
        raise

if __name__ == "__main__":
    main()
