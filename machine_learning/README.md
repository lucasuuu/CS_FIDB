# CDCL – Use Cases Draft

This repository provides a standardized Python project structure for CDCL use cases,  
with **AR Forecast ML** as the initial example.

The goal is to allow any developer to **clone the repository and run the code locally**
with a consistent setup, without relying on IDE-specific hacks or environment-dependent paths.

---

## Project Structure

**Important**
> - Files under `secrets/` and `*.p8` private keys are intentionally excluded from Git.
> - No raw data files are stored in this repository.
> - `pipelines/config.yaml` contains Snowflake credentials — never commit real secrets.

```
.
├── configs/                 # Configuration files (YAML)
│   └── ar_forecast_ml.yaml  # Main run config (model type, dates, features)
├── pipelines/               # Pipeline scripts
│   └── config.yaml          # Snowflake connection config (credentials, NOT in Git)
├── secrets/                 # Private keys (excluded from Git)
│   └── snowflake_key.p8     # RSA private key for Snowflake key-pair auth
├── src/
│   ├── ar_forecast_ml/      # Main package for AR forecasting
│   │   ├── cli.py           # Command-line interface
│   │   ├── config.py        # Configuration loading
│   │   ├── features/        # Feature engineering
│   │   │   └── build_features.py
│   │   ├── inference/       # Forecasting logic
│   │   │   └── forecast.py
│   │   ├── models/          # Model persistence
│   │   │   └── persistence.py
│   │   └── training/        # Model training
│   │       └── train.py
│   └── common/              # Shared utilities (reusable across projects)
│       ├── connect.py       # Snowflake connection (local + Databricks)
│       ├── dataloaders.py   # Data loading helpers
│       ├── date_utils.py    # Date utilities
│       └── snowflake_io.py  # Snowflake I/O helpers
├── pyproject.toml           # Project metadata and dependencies
├── requirements.txt         # Additional dependencies
└── README.md                # This file
```

---

## What This Project Does

AR Forecast ML trains a multi-output regression model to forecast three AR (Accounts Receivable) targets per business group per day:

| Target | Description |
|---|---|
| `TOTAL_LC` | Total local currency AR balance |
| `NEW_AR` | Newly created AR |
| `AR_CLEARED` | AR cleared/paid |

Data is pulled from Snowflake, features are engineered (lags, rolling windows, time parts, target encoding), and forecasts are written back to a Snowflake target table. Supports both **Random Forest** and **LightGBM** models.

---

## Prerequisites

- Python **3.10 or later**
- Git
- (Recommended) **VS Code**
- Snowflake account access with key-pair authentication

---

## Setup

### 1. Clone the repository
```bash
git clone https://dev.azure.com/<org>/<project>/_git/<repo>
cd CS_FIDB/machine_learning
```

### 2. Ensure you are on the correct branch
```bash
git switch master
git pull origin master
```

### 3. Create and activate a virtual environment
```bash
python -m venv .venv
.\.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On macOS/Linux
```

### 4. Install dependencies
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### 5. Configure Snowflake connection

Create `pipelines/config.yaml` (this file is excluded from Git):

```yaml
snowflake:
  account: "<account>.cn-northwest-1"
  host: "<account>.cn-northwest-1.aws.snowflakecomputing.cn"
  user: "<your_user>"
  role: "<your_role>"
  warehouse: "<your_warehouse>"
  database: "UC_CS_FIDB_P"
  schema: "PUBLIC"
  private_key_path: "secrets/snowflake_key.p8"       # path relative to machine_learning/
  private_key_passphrase: "<passphrase_or_null>"      # set null if key is not encrypted
  dbfs_key_path: "/dbfs/FileStore/secrets/snowflake_key.p8"  # Databricks only
```

Place your RSA private key at `secrets/snowflake_key.p8`.

---

## Running the Forecast

```bash
# Use default config (configs/ar_forecast_ml.yaml)
python -m ar_forecast_ml.cli

# Or specify a custom config file
python -m ar_forecast_ml.cli --config configs/my_config.yaml
```

The application will:
1. Load data from Snowflake
2. Build features (lags, rolling windows, target encoding)
3. Train a new model — or load a saved one if `use_saved_model` is set
4. Generate daily recursive forecasts for all business groups
5. Write results back to the Snowflake target table

---

## Key Configuration Options

Edit `configs/ar_forecast_ml.yaml` to control run behavior:

| Parameter | Description |
|---|---|
| `run.model_type` | `rf` (Random Forest) or `lgbm` (LightGBM) |
| `run.use_saved_model` | `null` to train fresh, or a date string like `"2026-04-08"` to load a saved model |
| `run.use_param_search` | `true` to auto-tune target encoding smoothing via cross-validation |
| `run.target_encoding_smoothing` | Fixed smoothing value used when `use_param_search: false` |
| `window.train_start` | Training data start date |
| `window.train_end` | `auto` = day before forecast start |
| `window.forecast_start` | Forecast period start date |
| `window.forecast_end` | `auto_qend` = end of current quarter |

---

## Model Storage

Trained models are saved under `model_store/ar_forecast_ml/` with a date-stamped filename:

```
model_store/ar_forecast_ml/
├── model_rf_2026-04-08.joblib
├── feature_metadata_rf_2026-04-08.pkl
└── feature_metadata_rf_2026-04-08.json   # human-readable summary
```

To reuse a saved model without retraining, set in the config:
```yaml
run:
  use_saved_model: "2026-04-08"
```

---

## Running on Databricks

The connection layer auto-detects the Databricks runtime environment. On Databricks:
- The private key is read from DBFS (`dbfs_key_path` in `pipelines/config.yaml`)
- No other code changes are needed

Upload your private key to DBFS at the path specified in `dbfs_key_path` before running.
