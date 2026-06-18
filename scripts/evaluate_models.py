import argparse
import pandas as pd
import joblib
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

def smape(y_true, y_pred):
    return 100 * ((abs(y_true - y_pred) / ((abs(y_true) + abs(y_pred)) / 2)).mean())

def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "RMSE": mean_squared_error(y, pred, squared=False),
        "MAE": mean_absolute_error(y, pred),
        "sMAPE": smape(y, pred),
        "NRMSE": mean_squared_error(y, pred, squared=False) / abs(y).mean()
    }

parser = argparse.ArgumentParser()
parser.add_argument("--test_data", type=str)
parser.add_argument("--rf_model", type=str)
parser.add_argument("--xgb_model", type=str)
parser.add_argument("--lgbm_model", type=str)
parser.add_argument("--evaluation_report", type=str)
args = parser.parse_args()

# Load test data
df = pd.read_csv(os.path.join(args.test_data, "test.csv"))
X_test = df.drop(columns=["TotalSales"])
y_test = df["TotalSales"]

# Load models
rf = joblib.load(os.path.join(args.rf_model, "model.pkl"))
xgb = joblib.load(os.path.join(args.xgb_model, "model.pkl"))
lgbm = joblib.load(os.path.join(args.lgbm_model, "model.pkl"))

# Evaluate
results = {
    "RandomForest": evaluate(rf, X_test, y_test),
    "XGBoost": evaluate(xgb, X_test, y_test),
    "LightGBM": evaluate(lgbm, X_test, y_test),
}

# Save report
with open(args.evaluation_report, "w") as f:
    json.dump(results, f, indent=2)

print("Evaluation complete. Results:")
print(json.dumps(results, indent=2))
