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

```
.
├── configs/                 # Configuration files (YAML)
├── pipelines/               # Pipeline scripts (e.g., config.yaml for Snowflake)
├── secrets/                 # Private keys (excluded from Git)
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
│       ├── connect.py       # Snowflake connection
│       ├── dataloaders.py   # Data loading helpers
│       ├── date_utils.py    # Date utilities
│       └── snowflake_io.py  # Snowflake I/O helpers
├── pyproject.toml           # Project metadata and dependencies
├── requirements.txt         # Additional dependencies
└── README.md                # This file
```

---

## Prerequisites

- Python **3.10 or later**
- Git
- (Recommended) **VS Code**

---

## Quick Start (Local Development)

### 1. Clone the repository
```bash
git clone https://dev.azure.com/<org>/<project>/_git/<repo>
cd CS_FIDB\machine_learning
```

### 2. Ensure you are on the master branch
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

### 4. Install dependencies (standardized pip usage)
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### 5. Run the application
```bash
# Use default config (configs/ar_forecast_ml.yaml)
python -m ar_forecast_ml.cli

# Or specify a custom config file
python -m ar_forecast_ml.cli --config configs/my_config.yaml
```

The application will:
- Load data from Snowflake
- Build features
- Train or load a model (based on config)
- Generate forecasts and write results back to Snowflake