# src/ar_forecast_ml/config.py
from dataclasses import dataclass
from pathlib import Path
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional
import yaml
from common.date_utils import today, quarter_end


@dataclass
class ForecastConfig:
    # Snowflake
    database: str
    schema: str
    view_name: str
    target_table: str

    # Run options
    use_saved_model: Optional[str]
    use_param_search: bool
    target_encoding_smoothing: int
    model_store: Path
    target_model_types: Dict[str, str]   # e.g. {"total_lc": "rf", "new_ar": "lgbm"}

    # Windows
    train_start: date
    train_end: date
    forecast_start: date
    forecast_end: date

    # Model params per model type
    model_params_by_type: Dict[str, Dict[str, Any]]

    # categorical_features
    categorical_features: List[str]

    # features
    features: Dict[str, Any]

    aging_columns: List[str]
    target_cols: List[str]

    # Coarse-grain config (new_ar / ar_cleared at region+subregion level)
    coarse_model_store: Path
    coarse_group_cols: List[str]
    coarse_group_id_template: str
    coarse_categorical_features: List[str]
    coarse_target_cols: List[str]
    coarse_target_model_types: Dict[str, str]


def _to_date(v: Any) -> date:
    """Convert to date object"""
    if isinstance(v, date) and not isinstance(v, datetime):
        return v
    if isinstance(v, datetime):
        return v.date()
    return datetime.fromisoformat(str(v)).date()


def _merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two dictionaries"""
    out = dict(a or {})
    out.update(b or {})
    return out


def load_config(path: str = "configs/ar_forecast_ml.yaml") -> ForecastConfig:
    """
    Load configuration file
    
    Args:
        path: Configuration file path
    
    Returns:
        ForecastConfig: Configuration object
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    
    if not raw or "snowflake" not in raw or "run" not in raw or "window" not in raw:
        raise ValueError(f"Invalid config file structure: {path}")
    
    snow = raw["snowflake"]
    run = raw["run"]
    win = raw["window"]
    
    # ========== Date handling ==========
    # forecast_start
    fc_start_raw = win.get("forecast_start", "auto")
    if isinstance(fc_start_raw, str) and fc_start_raw.lower() == "auto":
        fc_start = today()
    else:
        fc_start = _to_date(fc_start_raw)
    
    # forecast_end
    fc_end_raw = win.get("forecast_end", "auto_qend")
    if isinstance(fc_end_raw, str) and fc_end_raw.lower() == "auto_qend":
        fc_end = quarter_end(fc_start)
    else:
        fc_end = _to_date(fc_end_raw)
    
    # train_start
    tr_start = _to_date(win["train_start"])
    
    # train_end
    tr_end_raw = win.get("train_end", "auto")
    if isinstance(tr_end_raw, str) and tr_end_raw.lower() == "auto":
        tr_end = fc_start - timedelta(days=1)
    else:
        tr_end = _to_date(tr_end_raw)
    
    # Validate date order
    if tr_start >= tr_end:
        raise ValueError(f"Training start {tr_start} must be before training end {tr_end}")
    if tr_end >= fc_start:
        print(f"⚠️ Warning: Training end {tr_end} is after or equal to forecast start {fc_start}")
    
    # ========== Model parameters ==========
    mp_all = raw.get("model_params", {}) or {}
    mp_default = mp_all.get("default", {}) or {}

    # Build per-type params dict
    target_model_types = run.get("target_model_types", {})
    if not target_model_types:
        raise KeyError("run.target_model_types is required in config (e.g. total_lc: rf, new_ar: lgbm)")

    model_params_by_type: Dict[str, Dict[str, Any]] = {}
    for mt in set(target_model_types.values()):
        model_params_by_type[mt] = _merge(mp_default, mp_all.get(mt, {}))
    
    # ========== Target encoding parameters ==========
    # use_saved_model: None or date string
    use_saved_model = run.get("use_saved_model", None)
    
    # If boolean, convert to None
    if isinstance(use_saved_model, bool):
        use_saved_model = None
    
    # If other non-string non-None value, convert to None
    if use_saved_model is not None and not isinstance(use_saved_model, str):
        use_saved_model = None
    
    # use_param_search
    use_param_search = run.get("use_param_search", False)
    if isinstance(use_param_search, str):
        use_param_search = use_param_search.lower() == 'true'
    
    # target_encoding_smoothing
    target_encoding_smoothing = run.get("target_encoding_smoothing", 10)
    if isinstance(target_encoding_smoothing, str):
        target_encoding_smoothing = int(target_encoding_smoothing)
    
    # ========== Other parameters ==========
    categorical_features = raw.get("categorical_features", []) or []
    features = raw.get("features", {}) or {}
    aging_columns = raw.get("aging_columns", [])
    target_cols = raw.get("target_cols", [])

    # ========== Coarse config ==========
    coarse = raw.get("coarse", {}) or {}
    coarse_model_store = Path(coarse.get("model_store", "model_store/ar_forecast_coarse"))
    coarse_group_cols = coarse.get("group_cols", ["region", "subregion", "date"])
    coarse_group_id_template = coarse.get("group_id_template", "{{region}}|{{subregion}}")
    coarse_categorical_features = coarse.get("categorical_features", ["region", "subregion"])
    coarse_target_cols = [c.lower() for c in coarse.get("target_cols", ["new_ar", "ar_cleared"])]
    coarse_target_model_types = coarse.get("target_model_types", {"new_ar": "lgbm", "ar_cleared": "lgbm"})

    # Ensure coarse model types are also in model_params_by_type
    for mt in set(coarse_target_model_types.values()):
        if mt not in model_params_by_type:
            model_params_by_type[mt] = _merge(mp_default, mp_all.get(mt, {}))

    # ========== Create configuration object ==========
    return ForecastConfig(
        database=snow["database"],
        schema=snow["schema"],
        view_name=snow["view_name"],
        target_table=snow["target_table"],
        use_saved_model=use_saved_model,
        use_param_search=use_param_search,
        target_encoding_smoothing=target_encoding_smoothing,
        model_store=Path(run["model_store"]),
        target_model_types=target_model_types,
        train_start=tr_start,
        train_end=tr_end,
        forecast_start=fc_start,
        forecast_end=fc_end,
        model_params_by_type=model_params_by_type,
        categorical_features=categorical_features,
        features=features,
        aging_columns=aging_columns,
        target_cols=target_cols,
        coarse_model_store=coarse_model_store,
        coarse_group_cols=coarse_group_cols,
        coarse_group_id_template=coarse_group_id_template,
        coarse_categorical_features=coarse_categorical_features,
        coarse_target_cols=coarse_target_cols,
        coarse_target_model_types=coarse_target_model_types,
    )


def print_config(cfg: ForecastConfig) -> None:
    """Print configuration information (for debugging)"""
    print("\n" + "="*60)
    print("📋 Current Configuration")
    print("="*60)
    print(f"Snowflake: {cfg.database}.{cfg.schema}.{cfg.view_name}")
    print(f"Target Table: {cfg.database}.{cfg.schema}.{cfg.target_table}")
    print(f"Target Model Types: {cfg.target_model_types}")
    print(f"Use Saved Model: {cfg.use_saved_model}")
    print(f"Use Param Search: {cfg.use_param_search}")
    print(f"Target Encoding Smoothing: {cfg.target_encoding_smoothing}")
    print(f"Model Store: {cfg.model_store}")
    print(f"Training Window: {cfg.train_start} ~ {cfg.train_end}")
    print(f"Forecast Window: {cfg.forecast_start} ~ {cfg.forecast_end}")
    print(f"Categorical Features: {len(cfg.categorical_features)}")
    print(f"Model Params: {cfg.model_params_by_type}")
    print("="*60 + "\n")