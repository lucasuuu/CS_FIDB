# src/ar_forecast_ml/inference/forecast.py
from datetime import timedelta
import numpy as np
import pandas as pd
from common.connect import get_snowpark_session


def _is_token_expired_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "390114" in msg or "authentication token has expired" in msg

def forecast_and_write(session, model, hist_df: pd.DataFrame, feature_metadata, cfg):
    """
    Generate daily recursive forecasts and append results to Snowflake.
    Supports MultiOutputRegressor for multi-target prediction (total_lc, new_ar, ar_cleared)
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
    target_cols = feature_metadata.get('target_cols', feature_metadata.get('taget_cols', ['total_lc']))  # 获取目标列，兼容旧 metadata
    is_multi_output = feature_metadata.get('is_multi_output', False)  # 是否多输出
    
    # If list format (backward compatibility), convert to metadata format
    if isinstance(feature_metadata, list):
        expected_feature_cols = feature_metadata
        target_encoder = None
        cat_features = []
        target_cols = ['total_lc']
        is_multi_output = False
    
    from sklearn.multioutput import MultiOutputRegressor
    is_multioutput_regressor = isinstance(model, MultiOutputRegressor)
    
    print(f"🔧 Using target encoder: {target_encoder is not None}")
    print(f"📊 Expected features: {len(expected_feature_cols)}")
    print(f"🎯 Target columns: {target_cols}")
    print(f"🎯 MultiOutputRegressor: {is_multioutput_regressor}")
    print(f"🎯 Multi-output mode: {is_multi_output}")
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
    total_groups = hist_df[gkey].nunique()
    print(f"📊 Total groups to process: {total_groups}")
    
    # Iterate through each group for prediction
    for group_idx, (gid, g) in enumerate(hist_df.groupby(gkey)):
        if group_idx % 100 == 0:
            print(f"   Processing group {group_idx}/{total_groups}")
        
        g = g.sort_values("date")
        last = g.iloc[-1]
        
        # Extract categorical feature values (for target encoding)
        cat_values = {}
        for cat_col in cat_features:
            if cat_col in g.columns:
                cat_values[cat_col] = last[cat_col]
            else:
                cat_values[cat_col] = 'missing'
        
        # Initialize historical values for all targets
        hist_dict = {}
        for target in target_cols:
            if target in g.columns:
                hist_dict[target] = list(g[target].tail(14))
            else:
                hist_dict[target] = [0] * 14
        
        # Calculate aging distribution (based on total_lc)
        if has_aging_data and 'total_lc' in g.columns:
            recent_g = g.tail(90)
            total_lc_sum = recent_g["total_lc"].sum()
            
            if total_lc_sum > 0 and len(recent_g) >= 30:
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
            }
            
            # Add lag and rolling features for each target
            for target in target_cols:
                hist = hist_dict[target]
                row_features[f"{target}_lag_1"] = safe_idx(hist, -1)
                row_features[f"{target}_lag_2"] = safe_idx(hist, -2)
                row_features[f"{target}_lag_3"] = safe_idx(hist, -3)
                row_features[f"{target}_lag_7"] = safe_idx(hist, -7)
                row_features[f"{target}_lag_14"] = safe_idx(hist, -14)
                row_features[f"{target}_roll_3"] = safe_mean(hist, 3)
                row_features[f"{target}_roll_7"] = safe_mean(hist, 7)
                row_features[f"{target}_roll_14"] = safe_mean(hist, 14)
            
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
            
            # ========== PREDICTION (Multi-output support) ==========
            pred_result = model.predict(X)
            
            # Check if it's multi-output (has 2D shape with multiple columns)
            if len(pred_result.shape) > 1 and pred_result.shape[1] > 1:
                # Multi-output mode: returns array of shape (1, n_targets)
                pred_log = pred_result[0]  # shape: (n_targets,)
                
                # Map predictions to target columns
                predictions = {}
                for i, target in enumerate(target_cols):
                    pred_value = float(np.expm1(pred_log[i]))
                    predictions[target] = max(0, pred_value)  # Ensure non-negative
            else:
                # Single-output mode (backward compatibility)
                pred_log = float(pred_result[0])
                predictions = {'total_lc': float(np.expm1(pred_log))}
                # Initialize other targets to 0 if not present
                for target in target_cols:
                    if target not in predictions:
                        predictions[target] = 0
            
            # Extract individual predictions
            pred_total_lc = predictions.get('total_lc', 0)
            pred_new_ar = predictions.get('new_ar', 0)
            pred_ar_cleared = predictions.get('ar_cleared', 0)
            
            # Aging breakdown (based on total_lc)
            aging_values = {}
            for col in aging_cols:
                aging_values[col] = pred_total_lc * aging_pcts.get(col, 0)
            
            # Save record
            record = {
                "date": d.date(),
                gkey: gid,
                "pred_total_lc": pred_total_lc,
                "pred_new_ar": pred_new_ar,
                "pred_ar_cleared": pred_ar_cleared,
                "pred_to_0_days": aging_values.get('to_0_days', 0),
                "pred_between_1_30_days": aging_values.get('between_1_30_days', 0),
                "pred_between_31_60_days": aging_values.get('between_31_60_days', 0),
                "pred_between_61_90_days": aging_values.get('between_61_90_days', 0),
                "pred_between_91_120_days": aging_values.get('between_91_120_days', 0),
                "pred_over_120_days": aging_values.get('over_120_days', 0),
            }
            
            # Add debug information (individual group columns)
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
            
            # Update history for all targets
            for target in target_cols:
                hist_dict[target].append(predictions.get(target, 0))
                hist_dict[target] = hist_dict[target][-14:]
    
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
        if 'pred_new_ar' in out_df.columns:
            print(f"   pred_new_ar: min={out_df['pred_new_ar'].min():.2f}, "
                  f"mean={out_df['pred_new_ar'].mean():.2f}, "
                  f"max={out_df['pred_new_ar'].max():.2f}")
        if 'pred_ar_cleared' in out_df.columns:
            print(f"   pred_ar_cleared: min={out_df['pred_ar_cleared'].min():.2f}, "
                  f"mean={out_df['pred_ar_cleared'].mean():.2f}, "
                  f"max={out_df['pred_ar_cleared'].max():.2f}")
    
    # Write to Snowflake
    print(f"\n💾 Writing {len(out_df)} rows to Snowflake...")
    try:
        session.write_pandas(
            out_df,
            table_name=table_name,
            database=database,
            schema=schema,
            auto_create_table=True,
            overwrite=False,
        )
        print("✅ Forecast completed!")
    except Exception as e:
        if not _is_token_expired_error(e):
            raise

        print("⚠️ Snowflake token expired during write, reconnecting and retrying once...")
        retry_session = get_snowpark_session()
        try:
            retry_session.write_pandas(
                out_df,
                table_name=table_name,
                database=database,
                schema=schema,
                auto_create_table=True,
                overwrite=False,
            )
            print("✅ Forecast completed after re-authentication retry!")
        finally:
            try:
                retry_session.close()
            except Exception as close_err:
                print(f"⚠️ Retry session close warning: {close_err}")