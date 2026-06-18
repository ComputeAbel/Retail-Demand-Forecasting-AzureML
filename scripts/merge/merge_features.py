import sys
import os
import logging
import pandas as pd
import argparse
from pathlib import Path
import textwrap
import mltable
from common.mltable_utils import write_mltable_metadata

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--product_features", type=str, required=True)
    parser.add_argument("--store_features", type=str, required=True)
    parser.add_argument("--timestamp_features", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load MLTable datasets into dataframes
    logging.info(f"Loading product features from: {args.product_features}")
    product_df = mltable.load(args.product_features).to_pandas_dataframe()
    logging.info(f"Loaded {len(product_df)} rows from product features")

    logging.info(f"Loading store features from: {args.store_features}")
    store_df = mltable.load(args.store_features).to_pandas_dataframe()
    logging.info(f"Loaded {len(store_df)} rows from store features")

    logging.info(f"Loading timestamp features from: {args.timestamp_features}")
    timestamp_df = mltable.load(args.timestamp_features).to_pandas_dataframe()
    logging.info(f"Loaded {len(timestamp_df)} rows from timestamp features")

    # Merge step by key
    key_column = "RowId"
    logging.info(f"Merging datasets on key column: {key_column}")
    merged_df = product_df.merge(store_df, on=key_column, how="left", suffixes=("", "_store"))
    merged_df = merged_df.merge(timestamp_df, on=key_column, how="left", suffixes=("", "_ts"))

    # Save merged parquet
    merged_file = output_path / "merged_features_dataset.parquet"
    merged_df.to_parquet(merged_file, index=False, engine="pyarrow", coerce_timestamps="us")
    logging.info(f"Merged features saved to {merged_file}")

    # Write MLTable metadata
    write_mltable_metadata(output_path)
    logging.info(f"MLTable metadata written to {output_path / 'MLTable'}")

if __name__ == "__main__":
    main()
