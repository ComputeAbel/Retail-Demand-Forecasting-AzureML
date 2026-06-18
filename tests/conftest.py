import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pathlib import Path


@pytest.fixture(scope="session")
def spark():
    spark_session = SparkSession.builder.master("local[*]").appName("TransformerTest").getOrCreate()
    yield spark_session
    spark_session.stop()

def assert_no_increased_sales_timestamp_duplicates(df_original, df_transformed):
    dup_original = df_original.groupBy("SalesTimestamp").count().filter(F.col("count") > 1)
    dup_transformed = df_transformed.groupBy("SalesTimestamp").count().filter(F.col("count") > 1)

    dup_original_count = dup_original.count()
    dup_transformed_count = dup_transformed.count()

    print(f"Duplicates in original: {dup_original_count}")
    print(f"Duplicates in transformed: {dup_transformed_count}")

    assert dup_transformed_count <= dup_original_count, (
        f"SalesTimestamp duplicates increased! "
        f"Original: {dup_original_count}, Transformed: {dup_transformed_count}"
    )


def assert_store_transformer_output(df_original, df_transformed):
    # Check not empty
    transformed_count = df_transformed.count()
    assert transformed_count > 0, "Transformed data is empty."

    # Check expected columns
    expected_cols = ["Store", "Level4", "IsDowntown", "IsMall", "StorePopularity", "StoreLevel4Combo"]
    for col in expected_cols:
        assert col in df_transformed.columns, f"Missing expected column: {col}"

    # Check row count did not unexpectedly reduce all to 0 (soft check, can tolerate aggregations)
    original_store_count = df_original.select("Store").distinct().count()
    transformed_store_count = df_transformed.select("Store").distinct().count()

    assert transformed_store_count > 0, "No stores in transformed data."
    assert transformed_store_count <= original_store_count, (
        f"Transformed Store count ({transformed_store_count}) is unexpectedly higher than original ({original_store_count})"
    )

def assert_calendar_transformer_output(df_original, df_transformed):
    # Check not empty
    transformed_count = df_transformed.count()
    assert transformed_count > 0, "Transformed data is empty."
    original_cols = [col for col in df_original]
    print("All original dataframe's columns")
    print(original_cols)
    
    # Check expected columns
    expected_cols = [
        "HolidaySeason", 
        "ChristmasSeason"
    ]

    for col in expected_cols:
        assert col in df_transformed.columns, f"Missing expected column: {col}"

    transformed_cols = [col for col in expected_cols if col not in df_transformed.columns]
    print("Transformed dataframe columns excluding expected")
    print(transformed_cols)


def assert_product_transformer_output(df_original, df_transformed):
    # Ensure output is not empty
    transformed_count = df_transformed.count()
    assert transformed_count > 0, "Transformed product data is empty."

    # Check expected columns
    expected_cols = [
        'ProductId',
        'Store',
        'Level4',
        'SalesTimestamp',
        'ProductPopularity',
        'ProductPopularityGroup',
        'ProductAgeGroup',
        'ProductAgeDays',
        'Level1_Level4Combo',
        'QuantityGroup',
        'ColorPopularity',
        'ColorPopularityGroup'
    ]
    for col in expected_cols:
        assert col in df_transformed.columns, f"Missing expected column: {col}"

    # Validate ProductId uniqueness decrease or same (due to possible aggregation)
    original_product_ids = df_original.select("ProductId").distinct().count()
    transformed_product_ids = df_transformed.select("ProductId").distinct().count()
    assert transformed_product_ids > 0, "No ProductIds found after transformation."
    assert transformed_product_ids <= original_product_ids, (
        f"Transformed ProductId count ({transformed_product_ids}) is unexpectedly higher than original ({original_product_ids})"
    )

    # Check no nulls in critical fields
    for col in ['ProductId', 'SalesTimestamp']:
        null_count = df_transformed.filter(F.col(col).isNull()).count()
        assert null_count == 0, f"Nulls found in critical column: {col}"

    # Optional: check that bins were created as expected (sample check)
    bins_to_check = ['ProductAgeGroup', 'ProductPopularityGroup', 'QuantityGroup', 'ColorPopularityGroup']
    for col in bins_to_check:
        distinct_values = df_transformed.select(col).distinct().rdd.flatMap(lambda x: x).collect()
        assert len(distinct_values) > 0, f"No bins found for {col}."
        print(f"{col} has bins: {distinct_values}")


def assert_timestamp_transformer_output(df_original, df_transformed):
    # Ensure output is not empty
    transformed_count = df_transformed.count()
    assert transformed_count > 0, "Transformed timestamp data is empty."

    # Check expected columns
    expected_cols = [
        "SalesTimestamp",
        "Covid",
        "DayOfWeek",
        "IsWeekend",
        "TimeOfDay",
        "IsDiscountWeekend",
        "HolidaySeason", 
        "ChristmasSeason"
    ]
    for col in expected_cols:
        assert col in df_transformed.columns, f"Missing expected column: {col}"

    # Check row count does not increase
    original_count = df_original.count()
    assert transformed_count <= original_count, (
        f"Transformed row count ({transformed_count}) is unexpectedly higher than original ({original_count})"
    )

    # Check no nulls in critical columns
    for col in ['SalesTimestamp', 'DayOfWeek', 'IsWeekend', 'TimeOfDay']:
        null_count = df_transformed.filter(F.col(col).isNull()).count()
        assert null_count == 0, f"Nulls found in critical column: {col}"

    # Verify type of SalesTimestamp
    ts_type = dict(df_transformed.dtypes)["SalesTimestamp"]
    assert "timestamp" in ts_type, f"SalesTimestamp is not timestamp type: {ts_type}"

    # log range of SalesTimestamp
    min_ts = df_transformed.select(F.min("SalesTimestamp")).collect()[0][0]
    max_ts = df_transformed.select(F.max("SalesTimestamp")).collect()[0][0]
    print(f"Min timestamp: {min_ts}, Max timestamp: {max_ts}")

    # Verify bins were created correctly
    distinct_times_of_day = df_transformed.select("TimeOfDay").distinct().rdd.flatMap(lambda x: x).collect()
    assert len(distinct_times_of_day) > 0, "No TimeOfDay bins created."
    print(f"TimeOfDay bins: {distinct_times_of_day}")

    # Verify covid was created correctly
    covid_values = df_transformed.select("covid").distinct().rdd.flatMap(lambda x: x).collect()
    assert set(covid_values).issubset({0, 1}), f"Covid column has unexpected values: {covid_values}"

    covid_count = df_transformed.filter(F.col("covid") == 1).count()
    print(f"Covid-flagged rows: {covid_count}")

    covid_date_min = F.to_date(F.lit("2020-02-01"))
    covid_date_max = F.to_date(F.lit("2022-02-28"))

    covid_rows_direct = df_transformed.filter(
        (F.to_date("SalesTimestamp") >= covid_date_min) & (F.to_date("SalesTimestamp") <= covid_date_max)
    ).count()

    assert covid_count <= covid_rows_direct, (
        f"Covid flagged rows ({covid_count}) exceeds expected rows in date range ({covid_rows_direct})"
    )

    



def assert_common_transformer_output(df_original, df_transformed, timestamp_col="SalesTimestamp"):
    """
    Generic reusable checks for transformed DataFrame vs original DataFrame.
    - Ensures transformed data is not empty.
    - Optionally checks SalesTimestamp duplicates and nulls if column exists.
    - Validates expected columns exist in the transformed DataFrame.
    """
    # Ensure transformed DataFrame is not empty
    transformed_count = df_transformed.count()
    assert transformed_count > 0, "Transformed data is empty."

    # Log row count comparison
    original_count = df_original.count()
    print(f"Original row count: {original_count}")
    print(f"Transformed row count: {transformed_count}")

    # Check for duplicate timestamps (if column exists in both)
    if timestamp_col in df_original.columns and timestamp_col in df_transformed.columns:
        dup_original = (
            df_original.groupBy(timestamp_col)
            .agg(F.count("*").alias("count"))
            .filter(F.col("count") > 1)
            .count()
        )
        dup_transformed = (
            df_transformed.groupBy(timestamp_col)
            .agg(F.count("*").alias("count"))
            .filter(F.col("count") > 1)
            .count()
        )
        print(f"Duplicates in original `{timestamp_col}`: {dup_original}")
        print(f"Duplicates in transformed `{timestamp_col}`: {dup_transformed}")

    # Check for null timestamps (if exists)
    if timestamp_col in df_original.columns:
        nulls_original = df_original.filter(F.col(timestamp_col).isNull()).count()
        print(f"Null `{timestamp_col}` in original: {nulls_original}")
    if timestamp_col in df_transformed.columns:
        nulls_transformed = df_transformed.filter(F.col(timestamp_col).isNull()).count()
        print(f"Null `{timestamp_col}` in transformed: {nulls_transformed}")



def load_all_parquet(spark: SparkSession, folder: Path):
    """Safely load all Parquet files from a folder (supports multiple files)."""
    parquet_files = list(folder.glob("*.parquet"))
    if not parquet_files:
        raise ValueError(f"No parquet files found in {folder}")
    df = spark.read.parquet(*[str(f) for f in parquet_files])
    return df
