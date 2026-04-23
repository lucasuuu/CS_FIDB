# src/ar_forecast_ml/training/train.py
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
import category_encoders as ce
import warnings
warnings.filterwarnings('ignore')

def find_best_smoothing(X, y, categorical_cols, smoothing_values=None):
    """
    Find the best smoothing value through cross validation
    """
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
            
            cv_folds = min(3, max(2, len(X)//100))
            scores = cross_val_score(
                model, X_encoded, y, 
                cv=cv_folds,
                scoring='neg_mean_absolute_error',
                n_jobs=-1
            )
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


def train_model(df: pd.DataFrame, cfg) -> Tuple[object, Dict[str, Any]]:
    print(f"Training window: {cfg.train_start} ~ {cfg.train_end}")
    
    # 1) Ensure date dtype and valid window
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().all():
        raise ValueError("All 'date' values are NaT after to_datetime; please check source data.")
    
    mask = (df["date"] >= pd.to_datetime(cfg.train_start)) & (df["date"] <= pd.to_datetime(cfg.train_end))
    if not mask.any():
        raise ValueError(f"No rows found in training window {cfg.train_start} ~ {cfg.train_end}.")
    
    # 2) Build features/target
    aging_cols_raw = getattr(cfg, "aging_columns", [])
    aging_cols_lower = [col.lower() for col in aging_cols_raw]
    
    target_cols = getattr(cfg, "target_cols", [])
    target_cols_lower = [col.lower() for col in target_cols]

    drop_cols = ["date", "group_id"] + aging_cols_lower + target_cols_lower
    X = df.drop(columns=drop_cols, errors="ignore")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    y = df[target_cols_lower].fillna(0).clip(lower=0)
    y_log = np.log1p(y)
    
    # 3) Get categorical features configuration
    cat_cols_from_cfg = cfg.categorical_features or []
    
    # 4) Handle object columns that are not categorical features
    all_object_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    non_cat_object_cols = [col for col in all_object_cols if col not in cat_cols_from_cfg]
    
    for col in non_cat_object_cols:
        le = LabelEncoder()
        X[col] = X[col].fillna('missing').astype(str)
        X[col] = le.fit_transform(X[col])
        print(f"Label encoded: {col} -> {len(le.classes_)} unique values")
    
    # 5) Apply target encoding to categorical features
    use_cat = [c for c in cat_cols_from_cfg if c in X.columns]
    
    # Save encoder and metadata
    feature_metadata = {
        'target_encoder': None,
        'categorical_features': use_cat,
        'feature_cols': None,
        'smoothing': None,
        'smoothing_search_results': None,
        'target_cols': target_cols_lower,
        'is_multi_output': True,
    }
    
    if use_cat:
        print(f"\n📊 Found {len(use_cat)} categorical features: {use_cat}")
        
        # Get use_param_search value and ensure boolean type
        use_param_search = getattr(cfg, 'use_param_search', False)
        
        # Convert to boolean if it's a string from YAML
        if isinstance(use_param_search, str):
            use_param_search = use_param_search.lower() == 'true'
        
        # Debug output
        print(f"   use_param_search raw value: {getattr(cfg, 'use_param_search', 'NOT SET')}")
        print(f"   use_param_search converted: {use_param_search}")
        
        if use_param_search:
            # Automatically find best smoothing
            sample_target = target_cols_lower[0]
            print("\n🔍 Entering auto search mode...")
            print("\n🔍 use_param_search=True: Automatically finding best smoothing value...")
            
            train_indices = X.loc[mask].index
            train_size = min(50000, len(train_indices))
            sample_indices = np.random.choice(train_indices, train_size, replace=False)
            X_sample = X.loc[sample_indices]
            y_sample = y_log[sample_target].loc[sample_indices]
            
            best_smoothing, search_results = find_best_smoothing(
                X_sample, y_sample, use_cat
            )
            feature_metadata['smoothing'] = best_smoothing
            feature_metadata['smoothing_search_results'] = search_results
        else:
            # Use fixed smoothing value
            best_smoothing = getattr(cfg, 'target_encoding_smoothing', 10)
            print(f"\n📌 use_param_search=False: Using fixed smoothing value = {best_smoothing}")
            feature_metadata['smoothing'] = best_smoothing
        
        # Create target encoder
        target_encoder = ce.TargetEncoder(
            cols=use_cat,
            smoothing=best_smoothing,
            handle_unknown='value',
            handle_missing='value'
        )
        
        encoder_target = target_cols_lower[0]
        print(f"\n🔄 Applying target encoding...")
        X_cat_encoded = target_encoder.fit_transform(X[use_cat], y_log[encoder_target])
        
        X = X.drop(columns=use_cat)
        X = pd.concat([X, X_cat_encoded], axis=1)
        
        feature_metadata['target_encoder'] = target_encoder
        
        print(f"✅ Target encoding completed, feature dimension: {X.shape}")
        print(f"   Added {len(use_cat)} encoded columns")
    
    # 6) Filter training data
    X_train = X.loc[mask]
    y_train = y_log.loc[mask]
    
    # 7) Final validation and cleaning
    remaining_object = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    if remaining_object:
        print(f"⚠️ Warning: Still have non-numeric columns: {remaining_object}")
        for col in remaining_object:
            X_train[col] = pd.to_numeric(X_train[col], errors='coerce').fillna(0)
    
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns found in X_train")
    
    if X_train[numeric_cols].isna().any().any():
        X_train[numeric_cols] = X_train[numeric_cols].fillna(0)
    
    if np.isinf(X_train[numeric_cols]).any().any():
        X_train[numeric_cols] = X_train[numeric_cols].replace([np.inf, -np.inf], 0)
    
    if not np.isfinite(y_train.values).all():
        raise ValueError("Non-finite values found in y_train after log1p transform.")
    
    feature_cols = list(X_train.columns)
    feature_metadata['feature_cols'] = feature_cols
    
    print(f"\n📊 Training data statistics:")
    print(f"   Train shape: {X_train.shape}")
    print(f"   Number of features: {len(feature_cols)}")
    print(f"   Feature column examples: {feature_cols[:5]}...")
    
    # 8) Build model
    mt = cfg.model_type.lower()
    print(f"\n🤖 Building model: {mt}")
    
    if mt == "lgbm":
        base_model  = LGBMRegressor(**cfg.model_params)
        model = MultiOutputRegressor(base_model, n_jobs=-1)
    elif mt == "rf":
        base_model = RandomForestRegressor(**cfg.model_params)
        model = MultiOutputRegressor(base_model, n_jobs=-1)
    else:
        raise ValueError(f"Unsupported model_type: {cfg.model_type}")
    
    # 9) Fit
    print(f"\n🏋️ Starting training...")
    model.fit(X_train, y_train)
    print(f"✅ Model '{mt}' training completed!")
    
    return model, feature_metadata