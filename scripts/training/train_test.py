# imports
import os
import mlflow
import argparse
import mltable

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# define functions
def main(args):
    # print inputs
    print(f"data: {args.data}")
    print(f"n_estimators: {args.n_estimators}")
    print(f"max_depth: {args.max_depth}")
    print(f"max_features: {args.max_features}")

    # enable auto logging
    mlflow.autolog()

    # read in data
    tbl = mltable.load(args.data)
    # load into pandas
    df = tbl.to_pandas_dataframe()

    # process data
    X_train, X_test, y_train, y_test = process_data(df)

    max_features = "sqrt" if args.max_features == "sqrt" else float(args.max_features)
    model = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        max_features=max_features,
        n_jobs=-1,
        random_state=42
    )
    model.fit(X_train, y_train)

def encode_categoricals(df):
    for col in df.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    return df

def process_data(df):
    # After loading data
    X = df.drop(columns=["TotalSales", "SalesTimestamp"])
    y = df["TotalSales"]

    # Encode remaining categoricals safely
    X = encode_categoricals(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42
    )

    # return splits and encoder
    return X_train, X_test, y_train, y_test

def parse_args():
    # setup arg parser
    parser = argparse.ArgumentParser()

    # add arguments
    parser.add_argument("--data", help="mltable parquet files")
    parser.add_argument("--n_estimators", type=int, default=500)
    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--max_features", type=str, default="sqrt")

    # parse args
    args = parser.parse_args()

    # return args
    return args


# run script
if __name__ == "__main__":
    # parse args
    args = parse_args()

    # run main function
    main(args)