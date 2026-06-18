import argparse
import pandas as pd
from pathlib import Path
import logging
import mlflow

def setup_logger(log_file_path=None):
    handlers = [logging.StreamHandler()]
    if log_file_path:
        handlers.append(logging.FileHandler(log_file_path, mode='w'))
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers
    )

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_data', type=str, help='Input raw MLTable path')
    parser.add_argument('--processed_data', type=str, help='Output directory for processed MLTable')
    parser.add_argument('--ignore_columns', type=str, default='', help='Comma-separated list of columns to drop')
    return parser.parse_args()

def validate_schema(df, required_columns, file_name):
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        logging.error(f"Missing required columns {missing_cols} in {file_name} after cleaning.")
        raise ValueError(f"Schema validation failed: missing columns {missing_cols} in {file_name}")
    else:
        logging.info(f"Schema validation passed for {file_name}")

def main():
    args = parse_args()
    input_path = Path(args.raw_data)
    output_path = Path(args.processed_data)
    output_path.mkdir(parents=True, exist_ok=True)

    log_file = output_path / "preprocess.log"
    setup_logger(log_file)

    drop_columns = [col.strip().lower() for col in args.ignore_columns.split(',')] if args.ignore_columns else []
    logging.info(f"Columns to drop: {drop_columns if drop_columns else 'None'}")

    csv_files = list(input_path.glob("**/*.csv"))
    dfs = []
    if not csv_files:
        logging.warning("No CSV files found in input path!")

    for file in csv_files:
        logging.info(f"Processing file: {file}")
        try:
            df = pd.read_csv(file)
            logging.info(f"Original columns: {list(df.columns)}")

            df.columns = [col.strip().lower() for col in df.columns]

            if drop_columns:
                df = df.drop(columns=[col for col in drop_columns if col in df.columns], errors='ignore')
                logging.info(f"Columns after drop: {list(df.columns)}")

            # Identify required columns based on filename hint
            if 'sales' in file.name.lower():
                required_cols = ['salestimestamp']
            else:
                required_cols = ['date']

            # Validate schema
            validate_schema(df, required_cols, file.name)

            # Parse dates
            if 'salestimestamp' in df.columns:
                df['salestimestamp'] = pd.to_datetime(df['salestimestamp'])
            elif 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])

            dfs.append(df)
            mlflow.log_metric(f"{file.stem}_rows", df.shape[0])
            mlflow.log_metric(f"{file.stem}_columns", df.shape[1])

        except Exception as e:
            logging.error(f"Failed to process file {file}: {e}")
            raise

    if dfs:
        combined_df = pd.concat(dfs, ignore_index=True)
        logging.info(f"Combined DataFrame shape: {combined_df.shape}")

        output_file = output_path / "processed.parquet"
        combined_df.to_parquet(output_file, index=False)
        logging.info(f"Saved processed data to: {output_file}")

        mlflow.log_metric("total_processed_rows", combined_df.shape[0])
        mlflow.log_metric("total_processed_columns", combined_df.shape[1])
    else:
        logging.warning("No data to process; skipping output.")
        mlflow.log_metric("total_processed_rows", 0)

if __name__ == "__main__":
    main()
