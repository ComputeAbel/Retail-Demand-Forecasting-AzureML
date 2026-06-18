import argparse
import pandas as pd
import os
import json
import joblib
import glob
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

def smape(y_true, y_pred):
    return 100 * ((abs(y_true - y_pred) / ((abs(y_true) + abs(y_pred)) / 2)).mean())

def evaluate(model, X, y):
    preds = model.predict(X)
    return {
        "RMSE": mean_squared_error(y, preds, squared=False),
        "MAE": mean_absolute_error(y, preds),
        "sMAPE": smape(y, preds),
        "normalized_root_mean_squared_error": mean_squared_error(y, preds, squared=False) / abs(y).mean()
    }

parser = argparse.ArgumentParser()
parser.add_argument("--train_data", type=str)
parser.add_argument("--val_data", type=str)
parser.add_argument("--learning_rate", type=float)
parser.add_argument("--num_leaves", type=int)
parser.add_argument("--n_estimators", type=int)
parser.add_argument("--feature_fraction", type=float)
parser.add_argument("--model_output", type=str)
parser.add_argument("--metrics_output", type=str)
args = parser.parse_args()

train_path = glob.glob(os.path.join(args.train_data, "*.parquet"))[0]
val_path = glob.glob(os.path.join(args.val_data, "*.parquet"))[0]
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

X_train = train_df.drop(columns=["TotalSales"])
y_train = train_df["TotalSales"]
X_val = val_df.drop(columns=["TotalSales"])
y_val = val_df["TotalSales"]

model = lgb.LGBMRegressor(
    objective="regression",
    learning_rate=args.learning_rate,
    num_leaves=args.num_leaves,
    n_estimators=args.n_estimators,
    feature_fraction=args.feature_fraction,
    n_jobs=-1,
    random_state=42
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=10, verbose=False)

metrics = evaluate(model, X_val, y_val)
with open(args.metrics_output, "w") as f:
    json.dump(metrics, f, indent=2)

joblib.dump(model, os.path.join(args.model_output, "model.pkl"))
