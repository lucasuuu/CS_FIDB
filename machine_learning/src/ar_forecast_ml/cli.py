# src/ar_forecast_ml/cli.py
import sys
from common.connect import get_snowpark_session
from .config import load_config
from common.dataloaders import load_view
from .features.build_features import build_features
from .training.train import train_model
from .models.persistence import save_model_and_features, load_model_and_features
from .inference.forecast import forecast_and_write

def main():
    default_config = "configs/ar_forecast_ml.yaml"

    cfg_path = default_config
    if len(sys.argv) == 3 and sys.argv[1] == "--config":
        cfg_path = sys.argv[2]
    elif len(sys.argv) > 1:
        print("Usage: python -m ar_forecast_ml.cli [--config <config_file.yaml>]")
        print(f"Using default config: {default_config}")

    cfg = load_config(cfg_path)

    session = get_snowpark_session()
    try:
        df = build_features(load_view(session, cfg.view_name), cfg)

        use_saved = cfg.use_saved_model

        if use_saved is not None:
            print(f"[Info] Using saved models from: {use_saved}")
            try:
                models, feature_metadata = load_model_and_features(
                    cfg.model_store,
                    cfg.target_model_types,
                    version=use_saved
                )
            except FileNotFoundError as e:
                print(f"[Warning] {e}")
                print("[Info] Training new models instead...")
                models, feature_metadata = train_model(df, cfg)
                save_model_and_features(models, feature_metadata, cfg.model_store, cfg.target_model_types)
        else:
            print("[Info] Training new models...")
            models, feature_metadata = train_model(df, cfg)
            save_model_and_features(models, feature_metadata, cfg.model_store, cfg.target_model_types)

        forecast_and_write(session, models, df, feature_metadata, cfg)

        print("Forecast completed.")

    finally:
        if session:
            try:
                session.close()
                print("Snowpark session closed.")
            except Exception as e:
                print(f"[Warning] Failed to close Snowpark session: {e}")

if __name__ == "__main__":
    main()
