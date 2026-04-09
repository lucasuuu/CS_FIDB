# src/ar_forecast_ml/models/persistence.py
from pathlib import Path
import json
import joblib
import pickle
from datetime import datetime
from typing import Tuple, Optional, Dict, Any
import re


def save_model_and_features(model, feature_metadata, store: Path, model_type: str):
    """
    Save trained model and feature metadata to disk with timestamp.
    """
    store.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y-%m-%d")
    
    model_path = store / f"model_{model_type}_{timestamp}.joblib"
    meta_path = store / f"feature_metadata_{model_type}_{timestamp}.pkl"
    
    joblib.dump(model, model_path)
    
    with open(meta_path, 'wb') as f:
        pickle.dump(feature_metadata, f)
    
    debug_meta = {
        'timestamp': timestamp,
        'feature_count': len(feature_metadata.get('feature_cols', [])),
        'categorical_features': feature_metadata.get('categorical_features', []),
        'smoothing': feature_metadata.get('smoothing'),
        'has_encoder': feature_metadata.get('target_encoder') is not None,
    }
    
    json_path = store / f"feature_metadata_{model_type}_{timestamp}.json"
    json_path.write_text(json.dumps(debug_meta, indent=2), encoding="utf-8")
    
    print(f"✅ Saved model: {model_path}")
    print(f"✅ Saved feature metadata: {meta_path}")
    print(f"   - Timestamp: {timestamp}")
    print(f"   - Features: {debug_meta['feature_count']}")
    print(f"   - Smoothing: {debug_meta['smoothing']}")


def load_model_and_features(store: Path, model_type: str, version: Optional[str] = None) -> Tuple[object, Dict[str, Any]]:
    """
    Load trained model and feature metadata from disk.
    
    Args:
        store: Directory path where model and features are stored
        model_type: Type of model (e.g., 'lgbm', 'rf', 'hgb')
        version: Specific timestamp to load (e.g., "2026-04-08"), 
                 if None loads the latest model
    
    Returns:
        tuple: (model, feature_metadata)
    """
    if not store.exists():
        raise FileNotFoundError(f"Model store not found: {store}")
    

    model_pattern = f"model_{model_type}_*.joblib"
    model_files = list(store.glob(model_pattern))
    
    if not model_files:
        raise FileNotFoundError(f"No models found for type '{model_type}' in {store}")
    
    timestamps = []
    for f in model_files:
        match = re.search(rf"model_{model_type}_(\d{{4}}-\d{{2}}-\d{{2}})\.joblib", f.name)
        if match:
            timestamps.append(match.group(1))
    
    if not timestamps:
        raise ValueError(f"No valid timestamped models found")
    
    timestamps.sort(reverse=True)
    
    if version is None:
        selected_timestamp = timestamps[0]
        print(f"📌 Loading latest model: {selected_timestamp}")
    else:
        if version not in timestamps:
            available = ", ".join(timestamps[:5])
            raise FileNotFoundError(
                f"Model with date '{version}' not found. "
                f"Available models: {available}"
            )
        selected_timestamp = version
        print(f"📌 Loading model from: {selected_timestamp}")
    
    model_path = store / f"model_{model_type}_{selected_timestamp}.joblib"
    meta_path = store / f"feature_metadata_{model_type}_{selected_timestamp}.pkl"
    
    model = joblib.load(model_path)
    
    with open(meta_path, 'rb') as f:
        feature_metadata = pickle.load(f)
    
    print(f"✅ Loaded model: {model_path}")
    print(f"✅ Loaded feature metadata: {meta_path}")
    print(f"   - Features: {len(feature_metadata.get('feature_cols', []))}")
    print(f"   - Has encoder: {feature_metadata.get('target_encoder') is not None}")
    print(f"   - Smoothing: {feature_metadata.get('smoothing', 'N/A')}")
    
    return model, feature_metadata