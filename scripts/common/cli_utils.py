from pathlib import Path
import argparse
import logging

def setup_logger(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )
    logging.info("Logger initialized.")

def validate_schema(df, required_columns, file_name):
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        logging.error(f"Missing required columns {missing_cols} in {file_name} after processing.")
        raise ValueError(f"Schema validation failed: missing columns {missing_cols} in {file_name}")
    else:
        logging.info(f"Schema validation passed for {file_name}")

def parse_input_output_args() -> tuple[Path, Path]:
    parser = argparse.ArgumentParser(description="Feature transformer or merger.")
    parser.add_argument("--input_data", type=str, required=True, help="Input data path (MLTable mounted folder).")
    parser.add_argument("--output_path", type=str, required=True, help="Output path (MLTable format expected).")
    args = parser.parse_args()

    input_data = Path(args.input_data)
    output_path = Path(args.output_path)
    return input_data, output_path


from pyspark.sql import SparkSession

def load_parquet_with_pattern(input_data: Path) -> 'pyspark.sql.DataFrame':
    parquet_files = list(input_data.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {input_data.resolve()}")

    df = SparkSession.builder.getOrCreate().read.parquet(*[str(p) for p in parquet_files])
    return df

