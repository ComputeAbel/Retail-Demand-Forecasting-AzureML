# Retail Demand Forecasting with Azure ML Pipelines

University HPC / Azure Machine Learning course project for building a modular retail demand forecasting workflow.

## Project Overview

This repository contains the cleaned, portfolio-ready version of an Azure ML demand forecasting project. The workflow uses Azure Machine Learning components and pipeline YAMLs to preprocess retail sales data, enrich it with weather and Iceland holiday/calendar context, engineer product/store/time features, and compare tree-based regression models.

The project is best read as a cloud ML engineering and HPC coursework project: it demonstrates pipeline orchestration, reusable environments, data validation, parallel preprocessing, PySpark feature engineering, and Azure ML hyperparameter sweeps. It should not be presented as a production deployment or as measured business-impact work.

## Azure ML Workflow

The repository is organized around three Azure ML pipeline jobs:

1. `pipelines/parallel_merge_pipeline.yaml`
   Preprocesses sales, weather, and calendar MLTable assets, then merges them into a single dataset. The sales preprocessing step is an Azure ML `parallel` component with mini-batch processing.

2. `pipelines/feature_transformations_pipeline.yaml`
   Runs modular PySpark feature transformers for product, store, and timestamp features, then merges the feature tables by `RowId`.

3. `pipelines/pipeline_demand_forecasting.yaml`
   Runs modeling preprocessing and random hyperparameter sweeps for Random Forest, XGBoost, and LightGBM regressors.

The YAML files intentionally preserve the original Azure ML component/pipeline structure. Compute targets and registered asset names such as `azureml:hi-ci02-ahg`, `azureml:cpu-cluster`, and `azureml:<asset>@latest` are workspace-specific and should be replaced for a new Azure ML workspace.

## Data Preprocessing

Preprocessing scripts live in `scripts/preprocessing/`.

- `preprocess_sales_parallel.py` cleans sales records in Azure ML mini-batches, validates required columns, parses timestamps, clips negative quantity/sales values, standardizes categorical fields, and writes parquet output.
- `preprocess_weather.py` removes unused location/timezone columns, parses dates, deduplicates weather rows by date, and validates date uniqueness.
- `preprocess_calendar.py` normalizes holiday dates from year/month/day fields and aggregates holidays by date to avoid row multiplication during joins.
- `preprocess.py` prepares modeling splits by adding features, encoding categorical columns, filling numeric nulls, and splitting by year.

The merge stage in `scripts/merge/merge_datasets.py` validates `RowId` uniqueness before and after joining weather/calendar data. This is a key guardrail against accidental row explosion.

## Feature Engineering

Feature engineering is implemented in two forms:

- PySpark transformers under `scripts/transformation/transformation_code/`
- A pandas modeling preprocessor in `scripts/preprocessing/preprocess.py`

The Spark feature pipeline creates:

- Product features: product popularity, product age, product age groups, product/category combinations, quantity bins, color popularity, and color popularity groups.
- Store features: downtown/mall flags, store popularity, and store/product hierarchy combinations.
- Timestamp features: hour, day of week, weekend flag, time-of-day bins, discount-weekend interaction, COVID-period flag, holiday season, and Christmas season.

Weather and calendar data are prepared and merged as contextual inputs. The final active modeling pipeline focuses on the engineered sales/product/store/time feature workflow; weather/calendar work should be described as explored and prepared unless a reproducible final model run uses those fields directly.

## Model Training and Comparison

Training components live in `components/training/` and `scripts/training/`.

Implemented regressors:

- `RandomForestRegressor`
- `XGBRegressor`
- `LGBMRegressor`

The demand forecasting pipeline defines Azure ML random sweeps for each model. The sweep objective is `normalized_root_mean_squared_error`, with up to 50 trials and 4 concurrent trials per model family.

Evaluation code in `scripts/evaluate_models.py` computes:

- RMSE
- MAE
- sMAPE
- Normalized RMSE

No final checked-in metrics report was found during cleanup, so this README does not claim a winning model or final performance value.

## Repository Structure

```text
components/        Azure ML command/parallel component definitions
pipelines/         Azure ML pipeline job YAMLs
scripts/           Python entrypoints and reusable preprocessing/feature/training code
environments/      Azure ML environment and Conda dependency definitions
feature_sets/      Azure ML feature set specs for product, store, and timestamp features
feature_store/     Feature store and entity configuration drafts
notebooks/         Sanitized development notebooks for data prep, feature engineering, training, and evaluation planning
tests/             Pytest validation and transformer tests
docs/              Technical summary, LinkedIn description, and cleanup notes
data/              Local data location; payloads are intentionally ignored for publication
```

## Setup Notes

This project was developed for Azure ML, so the most faithful reproduction path is through an Azure ML workspace rather than a purely local run.

1. Create or select an Azure ML workspace.
2. Create a local `.azureml/config.json` with your own workspace details. This file is ignored and should not be committed.
3. Register or recreate the input MLTable data assets expected by the pipeline YAMLs.
4. Register the environments under `environments/`.
5. Register components under `components/`.
6. Submit pipelines from `pipelines/`.
7. Update compute target names in YAML if your workspace uses different clusters.

The local Python environment used during cleanup did not include all runtime dependencies, so local pytest execution may require building an environment from the Azure ML Conda files.

## Notebooks

The active notebooks under `notebooks/` have been sanitized by clearing saved outputs and replacing hard-coded workspace identifiers with config-based Azure ML authentication. The checkpoint notebooks and Azure ML run artifacts are ignored.

Useful notebooks:

- `notebooks/data_fetching.ipynb`
- `notebooks/data_preparation.ipynb`
- `notebooks/feature_engineering.ipynb`
- `notebooks/setup_feature_store.ipynb`
- `notebooks/train_model.ipynb`
- `notebooks/evaluation_and_reporting.ipynb`
- `notebooks/exploratory_data_analysis.ipynb`

## Known Limitations

- Data payloads, parquet outputs, logs, model binaries, Azure run artifacts, and local workspace config are intentionally excluded from GitHub.
- Several tests reference old paths or local parquet fixtures and should be reviewed before claiming fully reproducible local test coverage.
- Some Azure ML import/path behavior reflects the original cloud workspace layout and is preserved unless clearly safe to change.
- Feature store YAMLs appear useful as project artifacts but should be validated before presenting them as a complete deployed feature store.
- Final model metrics were not found in checked-in outputs.

## Course Project Context

This was a university HPC/Azure ML project. The strongest portfolio framing is: cloud ML pipelines for demand forecasting, parallel preprocessing, feature engineering, model comparison, and evaluation scaffolding.
