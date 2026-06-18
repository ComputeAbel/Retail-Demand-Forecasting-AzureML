from common.cli_utils import parse_input_output_args, load_parquet_with_pattern, setup_logger
from transformation.transformation_code.timestamp_features import TimestampFeatureTransformer
from common.mltable_utils import write_mltable_metadata

def main():
    setup_logger()
    input_data, output_path = parse_input_output_args()

    # Load parquet(s)
    df = load_parquet_with_pattern(input_data)

    # Transform
    transformer = TimestampFeatureTransformer()
    df_transformed = transformer._transform(df)

    # Save transformed data
    output_subfolder = output_path / "data"
    df_transformed.write.mode("overwrite").parquet(str(output_subfolder))

    # Write MLTable
    write_mltable_metadata(output_path)

if __name__ == "__main__":
    main()