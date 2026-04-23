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
    model_type: str
    use_saved_model: Optional[str] 
    use_param_search: bool
    target_encoding_smoothing: int
    model_store: Path
    
    # Windows
    train_start: date
    train_end: date
    forecast_start: date
    forecast_end: date
    
    # Model params
    model_params: Dict[str, Any]
    
    # categorical_features
    categorical_features: List[str]
    
    # features
    features: Dict[str, Any]
    
    aging_columns: List[str]
    target_cols: List[str]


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
    model_type: str = run["model_type"]
    mp_all = raw.get("model_params", {}) or {}
    mp_default = mp_all.get("default", {}) or {}
    
    if model_type not in mp_all and not mp_default:
        raise KeyError(
            f"model_params for '{model_type}' not found. "
            f"Available keys: {list(mp_all.keys())}"
        )
    
    selected_params = _merge(mp_default, mp_all.get(model_type, {}))
    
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
    
    # ========== Create configuration object ==========
    return ForecastConfig(
        database=snow["database"],
        schema=snow["schema"],
        view_name=snow["view_name"],
        target_table=snow["target_table"],
        model_type=model_type,
        use_saved_model=use_saved_model,
        use_param_search=use_param_search,
        target_encoding_smoothing=target_encoding_smoothing,
        model_store=Path(run["model_store"]),
        train_start=tr_start,
        train_end=tr_end,
        forecast_start=fc_start,
        forecast_end=fc_end,
        model_params=selected_params,
        categorical_features=categorical_features,
        features=features,
        aging_columns=aging_columns,
        target_cols=target_cols
    )


def print_config(cfg: ForecastConfig) -> None:
    """Print configuration information (for debugging)"""
    print("\n" + "="*60)
    print("📋 Current Configuration")
    print("="*60)
    print(f"Snowflake: {cfg.database}.{cfg.schema}.{cfg.view_name}")
    print(f"Target Table: {cfg.database}.{cfg.schema}.{cfg.target_table}")
    print(f"Model Type: {cfg.model_type}")
    print(f"Use Saved Model: {cfg.use_saved_model}")
    print(f"Use Param Search: {cfg.use_param_search}")
    print(f"Target Encoding Smoothing: {cfg.target_encoding_smoothing}")
    print(f"Model Store: {cfg.model_store}")
    print(f"Training Window: {cfg.train_start} ~ {cfg.train_end}")
    print(f"Forecast Window: {cfg.forecast_start} ~ {cfg.forecast_end}")
    print(f"Categorical Features: {len(cfg.categorical_features)}")
    print(f"Model Params: {cfg.model_params}")
    print("="*60 + "\n")