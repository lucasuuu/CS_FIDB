# src/ar_forecast_ml/inference/forecast.py
from datetime import timedelta
import numpy as np
import pandas as pd

def forecast_and_write(session, model, hist_df: pd.DataFrame, feature_metadata, cfg):
    """
    Generate daily recursive forecasts and append results to Snowflake.
    """

    fc_start = cfg.forecast_start
    fc_end = cfg.forecast_end
    database = cfg.database
    schema = cfg.schema
    table_name = cfg.target_table
    model_type = cfg.model_type

    def safe_mean(lst, n):  
        return (sum(lst[-n:]) / len(lst[-n:])) if len(lst) >= n else (sum(lst) / len(lst) if lst else 0)
    
    def safe_idx(lst, k, default=0):
        if not lst:
            return default
        try:
            return lst[k] if len(lst) >= abs(k) else (lst[0] if lst else default)
        except IndexError:
            return default
    
    # Extract metadata
    target_encoder = feature_metadata.get('target_encoder')
    cat_features = feature_metadata.get('categorical_features', [])
    expected_feature_cols = feature_metadata['feature_cols']
    
    # If list format (backward compatibility), convert to metadata format
    if isinstance(feature_metadata, list):
        expected_feature_cols = feature_metadata
        target_encoder = None
        cat_features = []
    
    print(f"🔧 Using target encoder: {target_encoder is not None}")
    print(f"📊 Expected features: {len(expected_feature_cols)}")
    if cat_features:
        print(f"📋 Categorical features to encode: {cat_features}")
    
    # Convert to datetime
    fc_start_dt = pd.to_datetime(fc_start)
    fc_end_dt = pd.to_datetime(fc_end)
    
    print(f"📅 Forecasting: {fc_start_dt.date()} -> {fc_end_dt.date()}")
    print(f"🎯 Target: {database}.{schema}.{table_name}")
    
    # Process historical data
    hist_df = hist_df.copy()
    hist_df["date"] = pd.to_datetime(hist_df["date"], errors="coerce")
    hist_df = hist_df.dropna(subset=["date"])
    
    # Keep only data before forecast start
    mask = hist_df["date"] < fc_start_dt
    hist_df = hist_df.loc[mask]
    
    if hist_df.empty:
        raise ValueError(f"No historical data before {fc_start_dt.date()}")
    
    gkey = "group_id"
    hist_df = hist_df.sort_values("date").reset_index(drop=True)
    
    aging_cols = ['to_0_days', 'between_1_30_days', 'between_31_60_days',
                  'between_61_90_days', 'between_91_120_days', 'over_120_days']
    
    has_aging_data = all(col in hist_df.columns for col in aging_cols)
    if has_aging_data:
        print("✅ Historical aging data found")
    else:
        print("⚠️ No historical aging data found, using equal distribution")
    
    # Generate future dates
    days = (fc_end_dt - fc_start_dt).days + 1
    future_days = [fc_start_dt + timedelta(days=i) for i in range(days)]
    print(f"📆 Generating {len(future_days)} forecast days")
    
    records = []
    
    # Iterate through each group for prediction
    for gid, g in hist_df.groupby(gkey):
        g = g.sort_values("date")
        last = g.iloc[-1]
        
        # Extract categorical feature values (for target encoding)
        cat_values = {}
        for cat_col in cat_features:
            if cat_col in g.columns:
                cat_values[cat_col] = last[cat_col]
            else:
                cat_values[cat_col] = 'missing'
        
        # Initialize historical values
        lc_hist = list(g["total_lc"].tail(14))
        
        # Calculate aging distribution
        if has_aging_data:
            recent_g = g.tail(90)  # Increased to 90 days for more stability
            total_lc_sum = recent_g["total_lc"].sum()
            
            if total_lc_sum > 0 and len(recent_g) >= 30:  # Ensure sufficient data
                aging_pcts = {}
                for col in aging_cols:
                    aging_pcts[col] = recent_g[col].sum() / total_lc_sum
            else:
                # Use industry average distribution (conservative estimate)
                aging_pcts = {
                    'to_0_days': 0.35,
                    'between_1_30_days': 0.30,
                    'between_31_60_days': 0.20,
                    'between_61_90_days': 0.10,
                    'between_91_120_days': 0.03,
                    'over_120_days': 0.02
                }
    
            # Normalize
            total_pct = sum(aging_pcts.values())
            if total_pct > 0:
                for col in aging_cols:
                    aging_pcts[col] = aging_pcts[col] / total_pct
        else:
            aging_pcts = {col: 1.0 / len(aging_cols) for col in aging_cols}
        
        # Generate forecasts for each future date
        for d in future_days:
            # Build base features
            row_features = {
                "year": d.year,
                "month": d.month,
                "dayofweek": d.weekday(),
                "dayofmonth": d.day,
                "weekofyear": int(d.isocalendar().week),
                "if_special_gl": last.get("if_special_gl", 0),
                "if_applicant": last.get("if_applicant", 0),
                "low_gl_acc": last.get("low_gl_acc", 0),
                "if_bp": last.get("if_bp", 0),
                "if_kam": last.get("if_kam", 0),
                "if_eam": last.get("if_eam", 0),
                "if_csbp": last.get("if_csbp", 0),
                "lc_lag_1": lc_hist[-1] if len(lc_hist) >= 1 else 0,
                "lc_lag_2": safe_idx(lc_hist, -2),
                "lc_lag_3": safe_idx(lc_hist, -3),
                "lc_lag_7": safe_idx(lc_hist, -7),
                "lc_lag_14": safe_idx(lc_hist, -14),
                "lc_roll_3": safe_mean(lc_hist, 3),
                "lc_roll_7": safe_mean(lc_hist, 7),
                "lc_roll_14": safe_mean(lc_hist, 14),
            }
            
            # Key: Use target encoder to transform categorical features
            if target_encoder is not None and cat_features:
                # Prepare categorical features DataFrame
                cat_df = pd.DataFrame([cat_values])
                
                # Transform using encoder
                encoded = target_encoder.transform(cat_df)
                
                # Add encoded values to row_features
                for col in cat_features:
                    if col in encoded.columns:
                        row_features[col] = encoded[col].values[0]
                    else:
                        row_features[col] = 0
            
            # Build feature vector
            X = pd.DataFrame([row_features])
            X = X.reindex(columns=expected_feature_cols, fill_value=0)
            X = X.astype(float)
            
            # Validate
            missing_cols = set(expected_feature_cols) - set(X.columns)
            if missing_cols:
                for col in missing_cols:
                    X[col] = 0
            X = X[expected_feature_cols]
            
            # Predict
            pred_log = float(model.predict(X)[0])
            pred = float(np.expm1(pred_log))
            
            # Aging breakdown
            aging_values = {}
            for col in aging_cols:
                aging_values[col] = pred * aging_pcts.get(col, 0)
            
            # Save record
            record = {
                "date": d.date(),
                gkey: gid,
                "pred_total_lc": pred,
                "pred_to_0_days": aging_values.get('to_0_days', 0),
                "pred_between_1_30_days": aging_values.get('between_1_30_days', 0),
                "pred_between_31_60_days": aging_values.get('between_31_60_days', 0),
                "pred_between_61_90_days": aging_values.get('between_61_90_days', 0),
                "pred_between_91_120_days": aging_values.get('between_91_120_days', 0),
                "pred_over_120_days": aging_values.get('over_120_days', 0),
            }
            
            # Add debug information
            if "region" in last.index:
                record["region"] = last.get("region")
            if "subregion" in last.index:
                record["subregion"] = last.get("subregion")
            if "customer_segment" in last.index:
                record["customer_segment"] = last.get("customer_segment")
            if "biz_type" in last.index:
                record["biz_type"] = last.get("biz_type")
            if "cs_bp" in last.index:
                record["cs_bp"] = last.get("cs_bp")
            if "kam_group" in last.index:
                record["kam_group"] = last.get("kam_group")
            
            records.append(record)
            
            # Update history
            lc_hist.append(pred)
            lc_hist = lc_hist[-14:]
    
    # Create output
    out_df = pd.DataFrame(records)
    out_df["forecast_date"] = fc_start
    out_df["model_type"] = str(model_type)
    
    print(f"\n📊 Forecast Summary:")
    print(f"   Total records: {len(out_df)}")
    if len(out_df) > 0:
        print(f"   pred_total_lc: min={out_df['pred_total_lc'].min():.2f}, "
              f"mean={out_df['pred_total_lc'].mean():.2f}, "
              f"max={out_df['pred_total_lc'].max():.2f}")
    
    # Write to Snowflake
    print(f"\n💾 Writing {len(out_df)} rows to Snowflake...")
    session.write_pandas(
        out_df,
        table_name=table_name,
        database=database,
        schema=schema,
        auto_create_table=True,
        overwrite=False
    )
    print("✅ Forecast completed!")