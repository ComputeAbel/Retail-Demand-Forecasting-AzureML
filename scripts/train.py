import argparse
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import joblib

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data", type=str)
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--output_model", type=str)
    args = parser.parse_args()

    df = pd.read_csv(args.input_data)
    X = df.drop("target", axis=1)
    y = df["target"]

    model = RandomForestClassifier(n_estimators=args.n_estimators)
    model.fit(X, y)

    joblib.dump(model, f"{args.output_model}/model.joblib")