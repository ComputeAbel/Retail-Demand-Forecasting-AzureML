import pytest
import os
import sys
from pathlib import Path
from scripts import merge_features
from scripts.transformation import transform_timestamp, transform_product, transform_store
from tests.conftest import (
    assert_product_transformer_output,
    assert_store_transformer_output,
    assert_timestamp_transformer_output,
)

#real_data_path = base_dir / "final_project/data/processed/named-outputs/merged_data_output"

def test_merge_features_real_script(monkeypatch, tmp_path, spark):
    base_dir = Path(os.getcwd())
    # Use a small dummy dataset fallback to real merged data
    dummy_data_path = base_dir / "final_project/data/test/fixtures/strat_sales_quarter"  
    real_data_path = base_dir / "final_project/data/test/fixtures/basic"

    if dummy_data_path.exists():
        print("Using dummy test data for strict testing.")
        test_data_path = dummy_data_path
        expect_small = True
    else:
        print("Using real data, will run relaxed assertions.")
        test_data_path = real_data_path
        expect_small = False

    assert test_data_path.exists(), f"Test data not found at {test_data_path}"

    # Output folders per transformer
    timestamp_output = tmp_path / "timestamp"
    product_output = tmp_path / "product"
    store_output = tmp_path / "store"

    timestamp_output.mkdir()
    product_output.mkdir()
    store_output.mkdir()

    # Run transform_timestamp
        # Run transform_timestamp
    monkeypatch.setattr(sys, 'argv', [
        'transform_timestamp.py',
        '--input_data', str(test_data_path),
        '--output_path', str(timestamp_output)
    ])
    transform_timestamp.main()
    df_timestamp = spark.read.parquet(str(list(timestamp_output.rglob("*.parquet"))[0]))
    df_original = spark.read.parquet(str(test_data_path))
    assert_timestamp_transformer_output(df_original, df_timestamp)

    # Run transform_product
    monkeypatch.setattr(sys, 'argv', [
        'transform_product.py',
        '--input_data', str(test_data_path),
        '--output_path', str(product_output)
    ])
    transform_product.main()
    df_product = spark.read.parquet(str(list(product_output.rglob("*.parquet"))[0]))
    assert_product_transformer_output(df_original, df_product)

    # Run transform_store
    monkeypatch.setattr(sys, 'argv', [
        'transform_store.py',
        '--input_data', str(test_data_path),
        '--output_path', str(store_output)
    ])
    transform_store.main()
    df_store = spark.read.parquet(str(list(store_output.rglob("*.parquet"))[0]))
    assert_store_transformer_output(df_original, df_store)


    # Locate parquet files
    product_parquet = list(product_output.rglob("*.parquet"))[0]
    store_parquet = list(store_output.rglob("*.parquet"))[0]
    timestamp_parquet = list(timestamp_output.rglob("*.parquet"))[0]

    # Run merge_features
    merged_output = tmp_path / "merged_output"
    monkeypatch.setattr(sys, 'argv', [
        'merge_features.py',
        '--product_features', str(product_parquet),
        '--store_features', str(store_parquet),
        '--timestamp_features', str(timestamp_parquet),
        '--output_path', str(merged_output)
    ])
    merge_features.main()

    # Validate merged output
    output_parquet_files = list(merged_output.rglob("*.parquet"))
    assert output_parquet_files, "No merged output parquet files created."

    df_merged = spark.read.parquet(str(output_parquet_files[0]))
    actual_count = df_merged.count()
    print(f"Merged features created. Row count: {actual_count}")

    if expect_small:
        assert actual_count == 5000, f"Expected 5000 rows in dummy mode but got {actual_count}"
    else:
        assert actual_count > 1000, f"Too few rows for real data: {actual_count}"

    # Validate essential columns
    expected_cols = [
        "Store", "Level4", "IsDowntown", "IsMall", "StorePopularity", "StoreLevel4Combo",
        'ProductId', 'SalesTimestamp', 'ProductPopularity', 'ProductPopularityGroup',
        'ProductAgeGroup', 'ProductAgeDays', 'Level1_Level4Combo', 'QuantityGroup',
        'ColorPopularity', 'ColorPopularityGroup', "DayOfWeek", "IsWeekend",
        "TimeOfDay", "IsDiscountWeekend", "HolidaySeason", "ChristmasSeason"
    ]
    for col in expected_cols:
        assert col in df_merged.columns, f"Missing column: {col}"

    # Show small sample
    print(f"Merged DataFrame shape: ({df_merged.count()}, {len(df_merged.columns)})")
    print(f"Sample columns: {df_merged.columns[:10]}")
    print("Sample rows (first 5):")
    df_merged.select("RowId", "ProductId", "SalesTimestamp", "Store", "Level4").show(n=5, truncate=False)
