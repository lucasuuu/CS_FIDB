# src/ar_forecast_ml/models/persistence.py
from pathlib import Path
import json
import joblib
import pickle
from datetime import datetime
from typing import Tuple, Optional, Dict, Any
import re


def save_model_and_features(models: Dict[str, Any], feature_metadata: Dict[str, Any],
                             store: Path, target_model_types: Dict[str, str]):
    store.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d")

    for target, model in models.items():
        mt = target_model_types.get(target, "rf")
        model_path = store / f"model_{target}_{mt}_{timestamp}.joblib"
        joblib.dump(model, model_path)
        print(f"✅ Saved model: {model_path}")

    meta_path = store / f"feature_metadata_{timestamp}.pkl"
    with open(meta_path, 'wb') as f:
        pickle.dump(feature_metadata, f)

    debug_meta = {
        'timestamp': timestamp,
        'feature_count': len(feature_metadata.get('feature_cols', [])),
        'categorical_features': feature_metadata.get('categorical_features', []),
        'smoothing': feature_metadata.get('smoothing'),
        'has_encoder': feature_metadata.get('target_encoder') is not None,
        'target_model_types': target_model_types,
    }
    json_path = store / f"feature_metadata_{timestamp}.json"
    json_path.write_text(json.dumps(debug_meta, indent=2), encoding="utf-8")

    print(f"✅ Saved feature metadata: {meta_path}")
    print(f"   Timestamp: {timestamp}, Features: {debug_meta['feature_count']}, "
          f"Smoothing: {debug_meta['smoothing']}")


def load_model_and_features(store: Path, target_model_types: Dict[str, str],
                             version: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not store.exists():
        raise FileNotFoundError(f"Model store not found: {store}")

    meta_files = list(store.glob("feature_metadata_*.pkl"))
    timestamps = []
    for f in meta_files:
        match = re.search(r"feature_metadata_(\d{4}-\d{2}-\d{2})\.pkl", f.name)
        if match:
            timestamps.append(match.group(1))

    if not timestamps:
        raise FileNotFoundError(f"No saved metadata found in {store}")

    timestamps.sort(reverse=True)

    if version is None:
        selected_timestamp = timestamps[0]
        print(f"📌 Loading latest models: {selected_timestamp}")
    else:
        if version not in timestamps:
            available = ", ".join(timestamps[:5])
            raise FileNotFoundError(f"Version '{version}' not found. Available: {available}")
        selected_timestamp = version
        print(f"📌 Loading models from: {selected_timestamp}")

    models: Dict[str, Any] = {}
    for target, mt in target_model_types.items():
        model_path = store / f"model_{target}_{mt}_{selected_timestamp}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        models[target] = joblib.load(model_path)
        print(f"✅ Loaded model: {model_path}")

    meta_path = store / f"feature_metadata_{selected_timestamp}.pkl"
    with open(meta_path, 'rb') as f:
        feature_metadata = pickle.load(f)

    print(f"✅ Loaded feature metadata: {meta_path}")
    print(f"   Features: {len(feature_metadata.get('feature_cols', []))}, "
          f"Has encoder: {feature_metadata.get('target_encoder') is not None}")

    return models, feature_metadata
