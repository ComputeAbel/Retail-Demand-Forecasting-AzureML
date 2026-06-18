import argparse
import logging

def setup_logger(level=logging.INFO):
    """
    Sets up logging to stdout with a consistent format.
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )
    logging.info("Logger initialized.")

def validate_schema(df, required_columns, file_name):
    """
    Validates that the required columns exist in the DataFrame.
    Raises ValueError if missing.
    """
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        logging.error(f"Missing required columns {missing_cols} in {file_name} after processing.")
        raise ValueError(f"Schema validation failed: missing columns {missing_cols} in {file_name}")
    else:
        logging.info(f"Schema validation passed for {file_name}")

def parse_args():
    """
    Parses command-line arguments for raw and processed data paths.
    """
    parser = argparse.ArgumentParser(description="Preprocess MLTable dataset.")
    parser.add_argument('--raw_data', help='Input raw MLTable path')
    parser.add_argument('--processed_data', type=str, required=True,
                        help='Output directory for processed MLTable')
    return parser.parse_args()
