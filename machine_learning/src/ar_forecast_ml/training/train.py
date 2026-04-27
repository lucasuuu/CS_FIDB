# src/ar_forecast_ml/training/train.py
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import Ridge
import category_encoders as ce
import warnings
warnings.filterwarnings('ignore')


def find_best_smoothing(X, y, categorical_cols, smoothing_values=None):
    if smoothing_values is None:
        smoothing_values = [0, 1, 2, 5, 10, 20, 50, 100, 200]

    print("\n" + "="*60)
    print("🔍 Finding best smoothing parameter...")
    print("="*60)

    results = []
    for smoothing in smoothing_values:
        try:
            encoder = ce.TargetEncoder(
                cols=categorical_cols,
                smoothing=smoothing,
                handle_unknown='value',
                handle_missing='value'
            )
            X_encoded = encoder.fit_transform(X[categorical_cols], y)
            model = Ridge(alpha=1.0)
            cv_folds = min(3, max(2, len(X) // 100))
            scores = cross_val_score(model, X_encoded, y, cv=cv_folds,
                                     scoring='neg_mean_absolute_error', n_jobs=-1)
            mae = -scores.mean()
            results.append({'smoothing': smoothing, 'mae': mae})
            print(f"  smoothing={smoothing:3d}: MAE={mae:.4f}")
        except Exception as e:
            print(f"  smoothing={smoothing}: failed - {str(e)[:50]}")
            results.append({'smoothing': smoothing, 'mae': float('inf')})

    best_result = min(results, key=lambda x: x['mae'])
    best_smoothing = best_result['smoothing']
    print(f"\n✅ Best smoothing value: {best_smoothing}")
    print(f"   Corresponding MAE: {best_result['mae']:.4f}")
    print("="*60 + "\n")
    return best_smoothing, results


def _build_model(model_type: str, params: Dict[str, Any]):
    mt = model_type.lower()
    if mt == "lgbm":
        return LGBMRegressor(**params)
    elif mt == "rf":
        return RandomForestRegressor(**params)
    elif mt == "hgb":
        return HistGradientBoostingRegressor(**params)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")


def train_model(
    df: pd.DataFrame,
    cfg,
    target_cols_override: List[str] = None,
    categorical_features_override: List[str] = None,
    target_model_types_override: Dict[str, str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Train one model per target column.

    Returns:
        models: dict mapping target name -> fitted model
        feature_metadata: shared metadata (encoder, feature cols, etc.)
    """
    print(f"Training window: {cfg.train_start} ~ {cfg.train_end}")

    target_cols_lower = [c.lower() for c in (target_cols_override or getattr(cfg, "target_cols", []))]
    cat_cols_from_cfg = categorical_features_override if categorical_features_override is not None else (cfg.categorical_features or [])
    target_model_types = target_model_types_override or cfg.target_model_types

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().all():
        raise ValueError("All 'date' values are NaT after to_datetime.")

    mask = (df["date"] >= pd.to_datetime(cfg.train_start)) & \
           (df["date"] <= pd.to_datetime(cfg.train_end))
    if not mask.any():
        raise ValueError(f"No rows in training window {cfg.train_start} ~ {cfg.train_end}.")

    aging_cols_lower = [c.lower() for c in getattr(cfg, "aging_columns", [])]

    drop_cols = ["date", "group_id"] + aging_cols_lower + target_cols_lower
    X = df.drop(columns=drop_cols, errors="ignore")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    y = df[target_cols_lower].fillna(0).clip(lower=0)
    y_log = np.log1p(y)

    # ── Encode non-categorical object columns ──────────────────────────────
    all_object_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    non_cat_object_cols = [c for c in all_object_cols if c not in cat_cols_from_cfg]
    for col in non_cat_object_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].fillna('missing').astype(str))
        print(f"Label encoded: {col} -> {len(le.classes_)} unique values")

    # ── Target encoding (fit once, shared across all targets) ──────────────
    use_cat = [c for c in cat_cols_from_cfg if c in X.columns]
    feature_metadata: Dict[str, Any] = {
        'target_encoder': None,
        'categorical_features': use_cat,
        'feature_cols': None,
        'smoothing': None,
        'smoothing_search_results': None,
        'target_cols': target_cols_lower,
        'target_model_types': target_model_types,
    }

    if use_cat:
        print(f"\n📊 Found {len(use_cat)} categorical features: {use_cat}")
        X_train_for_enc = X.loc[mask]
        y_train_for_enc = y_log.loc[mask]

        use_param_search = getattr(cfg, 'use_param_search', False)
        if isinstance(use_param_search, str):
            use_param_search = use_param_search.lower() == 'true'

        if use_param_search:
            print("\n🔍 use_param_search=True: finding best smoothing...")
            train_size = min(50000, len(X_train_for_enc))
            sample_idx = np.random.choice(X_train_for_enc.index, train_size, replace=False)
            best_smoothing, search_results = find_best_smoothing(
                X_train_for_enc.loc[sample_idx],
                y_train_for_enc[target_cols_lower[0]].loc[sample_idx],
                use_cat
            )
            feature_metadata['smoothing_search_results'] = search_results
        else:
            best_smoothing = getattr(cfg, 'target_encoding_smoothing', 10)
            print(f"\n📌 use_param_search=False: smoothing={best_smoothing}")

        feature_metadata['smoothing'] = best_smoothing
        target_encoder = ce.TargetEncoder(
            cols=use_cat, smoothing=best_smoothing,
            handle_unknown='value', handle_missing='value'
        )
        target_encoder.fit(X_train_for_enc[use_cat], y_train_for_enc[target_cols_lower[0]])
        X_cat_encoded = target_encoder.transform(X[use_cat])
        X = pd.concat([X.drop(columns=use_cat), X_cat_encoded], axis=1)
        feature_metadata['target_encoder'] = target_encoder
        print(f"✅ Target encoding done. Feature dim: {X.shape}")

    # ── Final cleaning ─────────────────────────────────────────────────────
    X_train = X.loc[mask].copy()
    y_train = y_log.loc[mask].copy()

    remaining_obj = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    for col in remaining_obj:
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce').fillna(0)

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    X_train[numeric_cols] = X_train[numeric_cols].fillna(0).replace([np.inf, -np.inf], 0)

    feature_cols = list(X_train.columns)
    feature_metadata['feature_cols'] = feature_cols

    print(f"\n📊 Train shape: {X_train.shape}, features: {len(feature_cols)}")

    # ── Train one model per target with target-specific features ─────────
    models: Dict[str, Any] = {}
    per_target_feature_cols: Dict[str, list] = {}

    # Identify base features (non-lag, non-rolling)
    all_lag_roll_cols = [c for c in X_train.columns if '_lag_' in c or '_roll_' in c]
    base_feature_cols = [c for c in X_train.columns if c not in all_lag_roll_cols]

    for target in target_cols_lower:
        # Select only this target's lag/rolling features
        target_lag_roll = [c for c in all_lag_roll_cols if c.startswith(f"{target}_")]
        target_feature_cols = base_feature_cols + target_lag_roll

        X_train_target = X_train[target_feature_cols].copy()
        per_target_feature_cols[target] = target_feature_cols

        mt = target_model_types.get(target, "rf")
        params = cfg.model_params_by_type.get(mt, {})
        print(f"\n🤖 Training model for '{target}' using {mt.upper()}...")
        print(f"   Features: {len(target_feature_cols)} (base: {len(base_feature_cols)}, "
              f"target-specific: {len(target_lag_roll)})")

        model = _build_model(mt, params)
        model.fit(X_train_target, y_train[target])
        models[target] = model
        print(f"✅ '{target}' model trained.")

    feature_metadata['per_target_feature_cols'] = per_target_feature_cols
    feature_metadata['base_feature_cols'] = base_feature_cols

    return models, feature_metadata
