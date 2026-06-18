import argparse
import pandas as pd
import numpy as np
import os
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import glob

parser = argparse.ArgumentParser()
parser.add_argument("--input_data", type=str)
parser.add_argument("--train_output", type=str)
parser.add_argument("--val_output", type=str)
parser.add_argument("--test_output", type=str)
args = parser.parse_args()

# Load dataset
parquet_files = glob.glob(os.path.join(args.input_data, "*.parquet"))
assert len(parquet_files) == 1, "Expected exactly one parquet file"
df = pd.read_parquet(parquet_files[0])

def get_time_of_day(hour):
    if 0 <= hour < 6:
        return 'night'
    elif 6 <= hour < 12:
        return 'morning'
    elif 12 <= hour < 18:
        return 'afternoon'
    else:  # 18–24
        return 'evening'

def add_timestamp_features(df):
    df['SalesTimestamp'] = pd.to_datetime(df['SalesTimestamp'])
    df['Hour'] = df['SalesTimestamp'].dt.hour
    df['TimeOfDay'] = df['Hour'].apply(get_time_of_day)
    df['DayOfWeek'] = df['SalesTimestamp'].dt.day_name()
    df['IsWeekend'] = (df['SalesTimestamp'].dt.weekday >= 5).astype(int)
    return df

def add_store_features(df):
    df['IsDowntown'] = (df['StoreLocation'] == 'Downtown').astype(int)
    df['IsMall'] = (df['StoreType'] == 'Mall').astype(int)
    store_counts = df['Store'].value_counts()
    df['StorePopularity'] = df['Store'].map(store_counts)
    return df

def add_product_features(df):
    first_sale_dates = df.groupby('ProductId')['SalesTimestamp'].transform('min')
    df['ProductAgeDays'] = (df['SalesTimestamp'] - first_sale_dates).dt.days
    product_counts = df['ProductId'].value_counts()
    df['ProductPopularity'] = df['ProductId'].map(product_counts)
    color_counts = df['ProductColorId'].value_counts()
    df['ColorPopularity'] = df['ProductColorId'].map(color_counts)
    return df

df = add_timestamp_features(df)
df = add_store_features(df)
df = add_product_features(df)
df.drop(columns=['Hour'], inplace=True)

df["HolidaySeason"] = np.where(df["SalesQuarter"] == 4, 1, 0)
df["ChristmasSeason"] = np.where(pd.to_datetime(df["SalesTimestamp"]).dt.month == 12, 1, 0)

def bin_product_age(df):
    bins = [-1, 30, 180, 365, np.inf]
    labels = ['New', 'Medium', 'Old', 'Very Old']
    df['ProductAgeGroup'] = pd.cut(df['ProductAgeDays'], bins=bins, labels=labels)
    return df

def bin_product_popularity(df):
    bins = [-1, 100, 1000, 5000, np.inf]
    labels = ['Rare', 'Common', 'Popular', 'Top Seller']
    df['ProductPopularityGroup'] = pd.cut(df['ProductPopularity'], bins=bins, labels=labels)
    return df

def bin_quantity(df):
    bins = [-1, 1, 5, 10, np.inf]
    labels = ['Very Low', 'Low', 'Medium', 'High']
    df['QuantityGroup'] = pd.cut(df['Quantity'], bins=bins, labels=labels)
    return df

def bin_color_popularity(df):
    bins = [-1, 100, 1000, 5000, np.inf]
    labels = ['RareColor', 'CommonColor', 'PopularColor', 'TopColor']
    df['ColorPopularityGroup'] = pd.cut(df['ColorPopularity'], bins=bins, labels=labels)
    return df

def create_cross_features(df):
    df['IsDiscountWeekend'] = df['Discounted'] * df['IsWeekend']
    df['StoreLevel4Combo'] = df['Store'].astype(str) + '_' + df['Level4'].astype(str)
    df['Level1_Level4Combo'] = df['Level1'].astype(str) + '_' + df['Level4'].astype(str)
    return df

df = bin_product_age(df)
df = bin_product_popularity(df)
df = bin_quantity(df)
df = bin_color_popularity(df)
df = create_cross_features(df)

# Basic imputing: Fill missing numeric with median
for col in df.select_dtypes(include="number"):
    df[col] = df[col].fillna(df[col].median())

# Label encode categorical columns
for col in df.select_dtypes(include="object"):
    df[col] = df[col].astype(str).fillna("Unknown")
    df[col] = LabelEncoder().fit_transform(df[col])

# Perform 3-way time-based split
df_train = df[df["SalesYear"] < 2023]
df_val   = df[df["SalesYear"] == 2023]
df_test  = df[df["SalesYear"] >= 2024]

import textwrap

def write_parquet_with_mltable(df, output_path):
    # Save parquet
    os.makedirs(output_path, exist_ok=True)
    df.to_parquet(os.path.join(output_path, "data.parquet"), index=False)

    # Write MLTable metadata
    mltable_yaml = textwrap.dedent("""\
        paths:
          - file: ./data.parquet
        transformations:
          - read_parquet:
              include_path_column: false
    """)
    with open(os.path.join(output_path, "MLTable"), "w") as f:
        f.write(mltable_yaml)

write_parquet_with_mltable(df_train, args.train_output)
write_parquet_with_mltable(df_val, args.val_output)
write_parquet_with_mltable(df_test, args.test_output)


# Save each as a parquet inside its respective output path
df_train.to_parquet(os.path.join(args.train_output, "data.parquet"), index=False)
df_val.to_parquet(os.path.join(args.val_output, "data.parquet"), index=False)
df_test.to_parquet(os.path.join(args.test_output, "data.parquet"), index=False)


