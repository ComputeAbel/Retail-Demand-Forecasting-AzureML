# Project Technical Summary

## Overview

This project is a university HPC / Azure Machine Learning course project for retail demand forecasting. It demonstrates an end-to-end cloud ML workflow using Azure ML components, pipeline YAMLs, MLTable assets, reusable environments, preprocessing scripts, PySpark feature transformers, model training components, and evaluation scaffolding.

The cleaned repository uses `HPC_Project_Final_Version/` as the canonical project source. The older `final_project/` folder was inspected only as a reference and was not merged into the final project.

## Main Workflows

The project is organized around three Azure ML workflows:

| Workflow | Pipeline | Purpose |
| --- | --- | --- |
| Preprocess and merge | `pipelines/parallel_merge_pipeline.yaml` | Clean sales, weather, and calendar MLTable inputs; merge them into a single MLTable output. |
| Feature transformation | `pipelines/feature_transformations_pipeline.yaml` | Generate product, store, and timestamp feature tables with PySpark and merge them by `RowId`. |
| Model training | `pipelines/pipeline_demand_forecasting.yaml` | Create modeling splits and run random sweeps for Random Forest, XGBoost, and LightGBM regressors. |

The repository preserves the original Azure ML component/pipeline structure and registered asset references. Compute names and asset names are workspace-specific and should be replaced before running in another Azure ML workspace.

## Repository Structure

| Path | Purpose |
| --- | --- |
| `components/` | Azure ML command and parallel component YAMLs. |
| `components/preprocessing/` | Components for sales, weather, calendar, and model-prep preprocessing. |
| `components/merge/` | Components for merging cleaned source datasets and engineered features. |
| `components/transformation/` | Components for product, store, and timestamp feature transforms. |
| `components/training/` | Random Forest, XGBoost, LightGBM, and sweep-test training components. |
| `pipelines/` | Azure ML pipeline job YAMLs. |
| `scripts/preprocessing/` | Data cleaning, validation, feature preparation, and train/validation/test split logic. |
| `scripts/merge/` | Dataset and feature merge logic. |
| `scripts/transformation/` | PySpark transformation entrypoints and transformer classes. |
| `scripts/training/` | Model training scripts. |
| `scripts/common/` | Shared logging, schema, MLTable, and Spark/parquet helpers. |
| `environments/` | Azure ML environment and Conda definitions. |
| `feature_store/` and `feature_sets/` | Feature store, entity, and feature set YAML drafts/specs. |
| `notebooks/` | Sanitized development notebooks for data prep, feature engineering, feature store setup, training, EDA, and evaluation planning. |
| `tests/` | Pytest tests and validation helpers. |
| `docs/` | Portfolio and cleanup documentation. |

## Data Inputs

The workflow uses three conceptual input sources:

- Retail sales transactions
- Weather data
- Iceland holiday/calendar data

Local data payloads are intentionally ignored for publication. Lightweight `MLTable` files under `data/raw/` are retained as examples of the expected Azure ML data asset format, but the large CSV/parquet payloads should not be committed.

## Preprocessing Details

### Sales

Implemented primarily in `scripts/preprocessing/preprocess_sales_parallel.py`.

Key behavior:

- Drops rows missing `TransactionId`, `ProductId`, or `SalesTimestamp`.
- Parses `SalesTimestamp`.
- Adds `SalesYear`, `SalesQuarter`, and `SalesMonth`.
- Clips negative `Quantity` and `TotalSales` values to zero.
- Fills missing `Discounted` values with `0`.
- Standardizes selected categorical columns.
- Writes parquet mini-batch outputs for Azure ML.

The corresponding Azure ML component is a `parallel` component with mini-batch processing. This is the clearest HPC-oriented part of the project.

### Weather

Implemented in `scripts/preprocessing/preprocess_weather.py`.

Key behavior:

- Drops unused timezone/location columns when present.
- Parses and validates `date`.
- Drops invalid dates.
- Deduplicates weather rows by date.
- Writes `processed_weather.parquet`.

### Calendar

Implemented in `scripts/preprocessing/preprocess_calendar.py`.

Key behavior:

- Builds a normalized `date` column from `year`, `month`, and `day`.
- Aggregates holiday names and primary types by date.
- Enforces one row per date before merge.
- Writes `processed_calendar.parquet`.

### Merge

Implemented in `scripts/merge/merge_datasets.py`.

The merge logic:

- Loads parquet folders.
- Creates a normalized date from `SalesTimestamp`.
- Validates weather/calendar date uniqueness.
- Left joins sales with weather and calendar data.
- Checks that `RowId` remains unique after joining.
- Writes `merged_dataset.parquet` and MLTable metadata.

The `RowId` uniqueness checks are an important data-quality guardrail because holiday/calendar joins can otherwise multiply sales rows.

## Feature Engineering

Feature engineering is split into modular PySpark transformer groups:

| Feature group | Transformer file | Examples |
| --- | --- | --- |
| Product | `scripts/transformation/transformation_code/product_features.py` | Product popularity, product age, product age group, product/category combinations, quantity bins, color popularity. |
| Store | `scripts/transformation/transformation_code/store_features.py` | Downtown/mall flags, store popularity, store-product hierarchy combinations. |
| Timestamp | `scripts/transformation/transformation_code/timestamp_features.py` | Hour, day of week, weekend flag, time of day, discount-weekend interaction, COVID-period flag, holiday season, Christmas season. |

The feature transformation pipeline writes each feature group as an MLTable/parquet output and then merges them by `RowId`.

There is also a pandas-based modeling preprocessor in `scripts/preprocessing/preprocess.py` that creates additional model-ready features, fills numeric missing values, label-encodes categorical columns, and splits by year:

- Train: before 2023
- Validation: 2023
- Test: 2024 and later

## Modeling and Evaluation

The training pipeline compares:

- `RandomForestRegressor`
- `XGBRegressor`
- `LGBMRegressor`

Each model family is configured as an Azure ML random sweep. The sweep objective is `normalized_root_mean_squared_error`, with up to 50 total trials and 4 concurrent trials.

Evaluation scripts compute:

- RMSE
- MAE
- sMAPE
- Normalized RMSE

No final checked-in model metrics report was found during cleanup. The repository should not claim a final winning model until a reproducible metrics artifact is added.

## Azure ML and HPC Elements

The project demonstrates:

- Azure ML CLI/SDK v2 YAML schemas.
- Command and parallel components.
- MLTable data assets and MLTable output metadata.
- Pipeline handoffs between preprocessing, feature engineering, and training stages.
- Azure ML environments for merge, feature engineering, and model training.
- PySpark feature transformations.
- Mini-batch parallel sales preprocessing.
- Random hyperparameter sweeps with concurrent trials.
- CPU-parallel training through model `n_jobs` settings.

## Notebooks

The active notebooks are:

- `notebooks/data_fetching.ipynb`
- `notebooks/data_preparation.ipynb`
- `notebooks/feature_engineering.ipynb`
- `notebooks/setup_feature_store.ipynb`
- `notebooks/train_model.ipynb`
- `notebooks/evaluation_and_reporting.ipynb`
- `notebooks/exploratory_data_analysis.ipynb`

Saved notebook outputs were cleared during cleanup because they contained Azure run IDs, artifact URIs, local cloud paths, and workspace metadata. Two notebook source cells that hard-coded Azure workspace identifiers were changed to `MLClient.from_config(...)`.

## Archive Folder Review

`final_project/` was treated as an older working/archive folder. Useful comparison findings:

- `final_project/scripts/common/utils.py` is byte-for-byte identical to `HPC_Project_Final_Version/scripts/common/utils.py`; no copy was needed.
- The archive contains extra experimental files such as calendar feature transforms, CLI helpers, additional environments, and generated outputs.
- No archive-only file was clearly required to understand or run the canonical Azure ML workflows.
- No archive code was copied into the canonical project during cleanup.

## Publishing Risks Found

The cleanup scan found:

- `.azureml/config.json` with workspace identifiers.
- Many `.amltmp` files with duplicated notebook/YAML content.
- Saved notebook outputs containing Azure subscription/resource/workspace identifiers, run IDs, blob paths, and local `/mnt/batch/.../Users/...` paths.
- Downloaded Azure ML artifacts and logs under `data/` and `notebooks/`.
- Large CSV/parquet data payloads and generated feature outputs.
- Python caches and pytest caches.

No obvious plaintext OpenWeatherMap or Calendarific API key was found in the active source/notebook files after sanitization, but a final pre-push secret scan is still recommended.

## Known Limitations

- Some tests reference stale `final_project/...` paths or local parquet fixtures.
- Some Azure ML YAML references are workspace-specific.
- Feature store YAMLs appear draft-like and should be validated before claiming a complete feature store deployment.
- The local cleanup environment did not include all project dependencies, so the full test suite was not run.
- Final model performance values were not found in checked-in artifacts.
