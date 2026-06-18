import pandas as pd
from pathlib import Path
import logging
import utils
import mltable

def safe_preprocess_calendar(calendar_df):
    # Ensure clean 'date'
    if {'year', 'month', 'day'}.issubset(calendar_df.columns):
        calendar_df['date'] = pd.to_datetime(calendar_df[['year', 'month', 'day']])
    else:
        logging.error("'year', 'month' or 'day' columns are missing")
        raise ValueError("Required columns are missing: either ('year', 'month', 'day')")

    # Aggregate to avoid row explosion in merges
    calendar_df_clean = calendar_df.groupby('date').agg({
        'primary_type': lambda x: ','.join(sorted(set(x))),
        'name': lambda x: ','.join(sorted(set(x)))
    }).reset_index()

    # Ensure strictly 1 row per date
    assert calendar_df_clean['date'].is_unique, "Calendar still has duplicate dates after aggregation!"

    return calendar_df_clean

def main():
    args = utils.parse_args()
    output_path = Path(args.processed_data)
    output_path.mkdir(parents=True, exist_ok=True)

    utils.setup_logger()

    try:
        tbl = mltable.load(args.raw_data)
        df = tbl.to_pandas_dataframe()
        logging.info(f"Loaded raw calendar data shape: {df.shape}")
        logging.info(f"Columns: {list(df.columns)}")

        # Process safely
        df_clean = safe_preprocess_calendar(df)
        logging.info(f"After preprocessing, calendar shape: {df_clean.shape}")

        # Validate schema before saving
        utils.validate_schema(df_clean, required_columns=['date'], file_name="MLTable_asset")

        # Save as parquet
        output_file = output_path / "processed_calendar.parquet"
        df_clean.to_parquet(
            output_file,
            index=False,
            engine="pyarrow",
            coerce_timestamps="us"
        )
        logging.info(f"Saved cleaned calendar data to: {output_file}")

    except Exception as e:
        logging.error(f"Failed to process MLTable: {e}")
        raise

if __name__ == "__main__":
    main()
