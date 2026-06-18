import pandas as pd
from pathlib import Path
import logging
import mltable
import utils

def safe_preprocess_weather(weather_df):
    # Drop irrelevant columns if present
    columns_to_drop = ['timezone_offset', 'longitude', 'latitude']
    weather_df = weather_df.drop(columns=[col for col in columns_to_drop if col in weather_df.columns], errors='ignore')
    logging.info(f"Columns after drop: {list(weather_df.columns)}")

    # Ensure 'date' exists and is datetime
    utils.validate_schema(weather_df, required_columns=['date'], file_name="MLTable")

    weather_df['date'] = pd.to_datetime(weather_df['date'], errors='coerce')

    # Drop invalid dates
    before = len(weather_df)
    weather_df = weather_df.dropna(subset=['date'])
    after = len(weather_df)
    logging.info(f"Dropped {before - after} rows with invalid 'date'")

    # Deduplicate on 'date'
    weather_df = weather_df.drop_duplicates(subset=['date'])

    assert weather_df['date'].is_unique, "Weather still has duplicate dates after deduplication!"

    return weather_df

def main():
    args = utils.parse_args()
    output_path = Path(args.processed_data)
    output_path.mkdir(parents=True, exist_ok=True)

    utils.setup_logger()

    try:
        tbl = mltable.load(args.raw_data)
        df = tbl.to_pandas_dataframe()
        logging.info(f"Loaded weather data shape: {df.shape}")

        df_clean = safe_preprocess_weather(df)
        logging.info(f"After preprocessing, weather shape: {df_clean.shape}")

        utils.validate_schema(df_clean, required_columns=['date'], file_name="MLTable_asset")

        output_file = output_path / "processed_weather.parquet"
        df_clean.to_parquet(
            output_file,
            index=False,
            engine="pyarrow",
            coerce_timestamps="us"
        )
        logging.info(f"Saved cleaned weather data to: {output_file}")

    except Exception as e:
        logging.error(f"Failed to process MLTable: {e}")
        raise

if __name__ == "__main__":
    main()
