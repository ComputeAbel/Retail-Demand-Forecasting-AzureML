import json
import argparse
import os
import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--evaluation_report", type=str)
parser.add_argument("--evaluation_visual", type=str)
args = parser.parse_args()

# Load evaluation metrics
with open(args.evaluation_report, "r") as f:
    results = json.load(f)

df = pd.DataFrame(results).T  # Transpose for easier plotting

# Create bar plot
fig, ax = plt.subplots(figsize=(10, 6))
df[["NRMSE", "MAE", "sMAPE"]].plot(kind="bar", ax=ax)
plt.title("Forecasting Metrics on Test Set")
plt.ylabel("Error")
plt.xticks(rotation=0)
plt.tight_layout()

# Save chart image
img_path = "forecast_comparison.png"
plt.savefig(img_path)

# Generate HTML report
html = f"""
<html>
<head><title>Model Evaluation Report</title></head>
<body>
<h2>Test Set Forecasting Comparison</h2>
<img src="{img_path}" width="600"/>

<h3>Metrics Table</h3>
{df.to_html(float_format="%.3f")}
</body>
</html>
"""

# Save HTML report
with open(args.evaluation_visual, "w") as f:
    f.write(html)
