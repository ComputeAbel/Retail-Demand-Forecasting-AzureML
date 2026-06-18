import pandas as pd
import pyarrow.parquet as pq
import glob
import os
from pathlib import Path
import mltable

#input_folder = "final_project/data/processed/named-outputs/merged_data_output"
#output_folder = "final_project/data/test"
#file_path = "final_project/data/processed//named-outputs/calendar_processed_output/processed_calendar.parquet"
#raw_folder = "final_project/data/raw/sales"
#raw_sales = "final_project/data/raw/sales/sales_data.csv"
#raw_weather = "final_project/data/raw/weather/weather_data.csv"
#df = pd.read_csv(raw_weather)
#print(df.head())
#print(df.shape)
#df_pre = df.preprocess_weather()
# Path to your file
#file_path = "final_project/data/processed/named-outputs/merged_data_output/merged_dataset.parquet"
#input_folder = "final_project/data/processed/named-outputs/merged_data_output"
#
## Load Parquet schema only
#parquet_file = pq.ParquetFile(file_path)
#schema = parquet_file.schema_arrow
#
## Inspect the specific column type
#print(schema)
#print("\nInspecting 'SalesTimestamp':")
#print(schema.field('SalesTimestamp'))


#print("\nInspecting 'date':")
#print(schema.field('date'))
#base_dir = Path(os.getcwd())
#df = pd.read_parquet(os.path.join(base_dir, input_folder))
#os.makedirs(output_folder, exist_ok=True)
#files = glob.glob(os.path.join(input_folder, "*.parquet"))
#
#for file in files:
    #df = pd.read_parquet(file)
#    df = pd.read_csv("final_project/data/raw/sales/sales_data.csv")
    #print(f"\nInspecting file: {file}, shape: {df.shape}")
#
#    unique_cols = []
#    total_rows = len(df)
#    rows_original = 1132606
#    print(f"TOTAL ROWS IS:{total_rows} but supposed to be:{rows_original}")
#    print(f"Difference: {total_rows-rows_original}")
#
#    for col in df.columns:
#        n_unique = df[col].nunique(dropna=False)
#        if n_unique == total_rows:
#            unique_cols.append(col)
#            print(f"Column '{col}' is UNIQUE ({n_unique} unique values)")
#        else:
#            print(f"ℹ Column '{col}' has {n_unique} unique values")
#
#    if not unique_cols:
#        print("⚠ No fully unique columns found in this file.")
#
#    print(f"📊 Candidate unique columns: {unique_cols}")
#
#    unique_pairs = df[['TransactionId', 'LineNum']].drop_duplicates().shape[0]    
#    if unique_pairs == total_rows:
#        print("Combination of 'TransactionId' + 'ProductId' is unique.")
#    else:
#        print(f"⚠ Combination is not unique. Unique pairs: {unique_pairs} vs total rows: {total_rows}")
#    # Example: TransactionId + SalesTimestamp
#    unique_pairs_test = df[['TransactionId', 'SalesTimestamp']].drop_duplicates().shape[0]
#    print(f"Unique TransactionId + SalesTimestamp pairs: {unique_pairs_test}")
#
#    unique_triple = df[['TransactionId', 'ProductId', 'LineNum']].drop_duplicates().shape[0]
#    print(f"Unique TransactionId + ProductId + LineNum combinations: {unique_triple} vs total rows: {len(df)}")
#
#    if unique_triple == len(df):
#        print("Combination of 'TransactionId' + 'ProductId' + 'LineNum' is fully unique.")
#    else:
#        print("Still not fully unique.")

    #dup_counts = df_original['SalesTimestamp'].value_counts()
    #dup_original_count = (dup_counts > 1).sum()
    #
    #print(f"Duplicates in original: {dup_original_count}")
    # Create matching output filename in the output folder
    #file_name = Path(file).name
    #output_file = os.path.join(output_folder, file_name)
#
    ## Save with forced microsecond precision
    #df.to_parquet(output_file, index=False, engine="pyarrow", coerce_timestamps="us")
#
    #print(f"Saved fixed file to: {output_file}")
# Ensure output folder exists


#
#import itertools
#
#def find_composite_keys(df, max_combination_size=3, verbose=True):
#    columns = df.columns.tolist()
#    total_rows = len(df)
#    best_keys = []
#
#    # Loop through combinations of 2 to max_combination_size
#    for size in range(2, max_combination_size + 1):
#        print(f"\nChecking all {size}-column combinations...")
#        for combo in itertools.combinations(columns, size):
#            try:
#                unique_combos = df[list(combo)].drop_duplicates().shape[0]
#                if verbose:
#                    print(f"Columns {combo} -> Unique combinations: {unique_combos}")
#
#                if unique_combos == total_rows:
#                    print(f"Columns {combo} form a FULLY UNIQUE composite key!")
#                    best_keys.append(combo)
#            except Exception as e:
#                print(f"⚠ Error checking {combo}: {e}")
#
#    if not best_keys:
#        print("No fully unique combinations found up to size", max_combination_size)
#    else:
#        print("\nBest found candidate keys:")
#        for key in best_keys:
#            print(f"  - {key}")
#
#    return best_keys
#
#
#df = pd.read_csv("final_project/data/raw/calendar/holidays_data.csv")
#df['date'] = pd.to_datetime(df[['year', 'month', 'day']])
##df = pd.read_csv("final_project/data/raw/sales/sales_data.csv")
#best_keys = find_composite_keys(df, max_combination_size=2)
#

def create_mock_dataset(input_parquet, output_folder, sample_size=5000, stratify_col=None, random_state=42, filename="merged_data_mock.parquet"):
    # Load full dataset
    df = pd.read_parquet(input_parquet)
    print(f"Loaded dataset: {df.shape}")

    # Check if stratification is needed and possible
    if stratify_col and stratify_col in df.columns:
        print(f"Performing stratified sampling by column: {stratify_col}")
        # Calculate proportionally safe sampling size per group
        grouped = df.groupby(stratify_col)
        sampled_df_list = []

        for name, group in grouped:
            group_sample_size = min(sample_size // len(grouped), len(group))
            sampled_group = group.sample(n=group_sample_size, random_state=random_state)
            sampled_df_list.append(sampled_group)
            print(f"   • Group '{name}' sampled {sampled_group.shape[0]} rows (original {group.shape[0]})")

        df_sampled = pd.concat(sampled_df_list).reset_index(drop=True)
    else:
        # Simple random sampling
        if sample_size >= len(df):
            print(f"⚠ Requested sample size >= dataset. Using full dataset.")
            df_sampled = df
        else:
            df_sampled = df.sample(n=sample_size, random_state=random_state)
            print(f"Simple sampled dataset: {df_sampled.shape}")

    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)

    output_file = os.path.join(output_folder, filename)
    df_sampled.to_parquet(output_file, index=False, engine="pyarrow", coerce_timestamps="us")

    print(f"Mock dataset saved to: {output_file} ({df_sampled.shape[0]} rows)")

if __name__ == "__main__":
    input_parquet = "final_project/data/processed/named-outputs/merged_data_output/merged_dataset.parquet"
    output_folder = "final_project/data/test/fixtures"

    # Random sampling only
    create_mock_dataset(input_parquet, output_folder, sample_size=5000)

    # Stratified sampling by 'SalesQuarter'
    create_mock_dataset(input_parquet, output_folder, sample_size=5000, stratify_col='SalesQuarter', filename="merged_data_mock_strat.parquet")


