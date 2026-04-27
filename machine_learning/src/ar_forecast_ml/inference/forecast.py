# src/ar_forecast_ml/inference/forecast.py
from datetime import timedelta
import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd
from common.connect import get_snowpark_session


def _is_token_expired_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "390114" in msg or "authentication token has expired" in msg


def forecast_and_write(session, model, hist_df: pd.DataFrame, feature_metadata, cfg):
    """
    Generate daily recursive forecasts and append results to Snowflake.
    Predictions are batched across all groups per day for performance.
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
    target_cols = feature_metadata.get('target_cols', feature_metadata.get('taget_cols', ['total_lc']))
    is_multi_output = feature_metadata.get('is_multi_output', False)

    if isinstance(feature_metadata, list):
        expected_feature_cols = feature_metadata
        target_encoder = None
        cat_features = []
        target_cols = ['total_lc']
        is_multi_output = False

    print(f"🔧 Using target encoder: {target_encoder is not None}")
    print(f"📊 Expected features: {len(expected_feature_cols)}")
    print(f"🎯 Target columns: {target_cols}")
    print(f"🎯 Multi-output mode: {is_multi_output}")
    if cat_features:
        print(f"📋 Categorical features to encode: {cat_features}")

    fc_start_dt = pd.to_datetime(fc_start)
    fc_end_dt = pd.to_datetime(fc_end)

    print(f"📅 Forecasting: {fc_start_dt.date()} -> {fc_end_dt.date()}")
    print(f"🎯 Target: {database}.{schema}.{table_name}")

    hist_df = hist_df.copy()
    hist_df["date"] = pd.to_datetime(hist_df["date"], errors="coerce")
    hist_df = hist_df.dropna(subset=["date"])
    hist_df = hist_df.loc[hist_df["date"] < fc_start_dt]

    if hist_df.empty:
        raise ValueError(f"No historical data before {fc_start_dt.date()}")

    hist_df = hist_df.sort_values("date").reset_index(drop=True)
    gkey = "group_id"

    aging_cols = ['to_0_days', 'between_1_30_days', 'between_31_60_days',
                  'between_61_90_days', 'between_91_120_days', 'over_120_days']
    has_aging_data = all(c in hist_df.columns for c in aging_cols)
    print("✅ Historical aging data found" if has_aging_data else "⚠️ No historical aging data, using equal distribution")

    days = (fc_end_dt - fc_start_dt).days + 1
    future_days = [fc_start_dt + timedelta(days=i) for i in range(days)]
    print(f"📆 Generating {len(future_days)} forecast days")

    # ── Pre-compute per-group static info ──────────────────────────────────
    group_ids = sorted(hist_df[gkey].unique())
    total_groups = len(group_ids)
    print(f"📊 Total groups to process: {total_groups}")

    group_data = {}
    for gid, g in hist_df.groupby(gkey):
        g = g.sort_values("date")
        last = g.iloc[-1]

        cat_values = {c: (last.get(c, 'missing') if c in g.columns else 'missing') for c in cat_features}

        hist_dict = {}
        for target in target_cols:
            hist_dict[target] = list(g[target].tail(30)) if target in g.columns else [0] * 30

        # Aging distribution
        if has_aging_data and 'total_lc' in g.columns:
            recent_g = g.tail(90)
            total_lc_sum = recent_g["total_lc"].sum()
            if total_lc_sum > 0 and len(recent_g) >= 30:
                aging_pcts = {c: recent_g[c].sum() / total_lc_sum for c in aging_cols}
            else:
                aging_pcts = {
                    'to_0_days': 0.35, 'between_1_30_days': 0.30,
                    'between_31_60_days': 0.20, 'between_61_90_days': 0.10,
                    'between_91_120_days': 0.03, 'over_120_days': 0.02
                }
            total_pct = sum(aging_pcts.values())
            if total_pct > 0:
                aging_pcts = {c: v / total_pct for c, v in aging_pcts.items()}
        else:
            aging_pcts = {c: 1.0 / len(aging_cols) for c in aging_cols}

        # Static feature values from last row
        static_feats = {
            "if_special_gl": last.get("if_special_gl", 0),
            "if_applicant":  last.get("if_applicant", 0),
            "low_gl_acc":    last.get("low_gl_acc", 0),
            "if_bp":         last.get("if_bp", 0),
            "if_kam":        last.get("if_kam", 0),
            "if_eam":        last.get("if_eam", 0),
            "if_csbp":       last.get("if_csbp", 0),
        }

        # Extra columns to carry through to output
        extra = {c: last.get(c) for c in ["region", "subregion", "customer_segment", "biz_type", "cs_bp", "kam_group"]
                 if c in last.index}

        group_data[gid] = {
            'last': last,
            'cat_values': cat_values,
            'hist_dict': hist_dict,
            'aging_pcts': aging_pcts,
            'static_feats': static_feats,
            'extra': extra,
        }

    # ── Pre-encode categorical features for all groups at once ─────────────
    if target_encoder is not None and cat_features:
        cat_df_all = pd.DataFrame([group_data[gid]['cat_values'] for gid in group_ids])
        encoded_all = target_encoder.transform(cat_df_all)
        for i, gid in enumerate(group_ids):
            group_data[gid]['encoded_cats'] = {
                c: encoded_all[c].values[i] for c in cat_features if c in encoded_all.columns
            }
    else:
        for gid in group_ids:
            group_data[gid]['encoded_cats'] = {}

    # ── Recursive forecast: outer loop = days, inner = groups (batched) ────
    records = []
    for day_idx, d in enumerate(future_days):
        if day_idx % 10 == 0:
            print(f"   Forecasting day {day_idx + 1}/{len(future_days)}: {d.date()}")

        rows = []
        for gid in group_ids:
            info = group_data[gid]
            hist_dict = info['hist_dict']

            row = {
                "year": d.year,
                "month": d.month,
                "dayofweek": d.weekday(),
                "dayofmonth": d.day,
                "weekofyear": int(d.isocalendar().week),
                "days_to_month_end": (pd.Timestamp(d) + MonthEnd(0) - pd.Timestamp(d)).days,
                "is_last_7_days": int((pd.Timestamp(d) + MonthEnd(0) - pd.Timestamp(d)).days <= 6),
                "is_first_7_days": int(d.day <= 7),
                **info['static_feats'],
            }

            for target in target_cols:
                hist = hist_dict[target]
                row[f"{target}_lag_1"]  = safe_idx(hist, -1)
                row[f"{target}_lag_2"]  = safe_idx(hist, -2)
                row[f"{target}_lag_3"]  = safe_idx(hist, -3)
                row[f"{target}_lag_7"]  = safe_idx(hist, -7)
                row[f"{target}_lag_14"] = safe_idx(hist, -14)
                row[f"{target}_lag_28"] = safe_idx(hist, -28)
                row[f"{target}_lag_30"] = safe_idx(hist, -30)
                row[f"{target}_roll_3"]  = safe_mean(hist, 3)
                row[f"{target}_roll_7"]  = safe_mean(hist, 7)
                row[f"{target}_roll_14"] = safe_mean(hist, 14)

            row.update(info['encoded_cats'])
            rows.append(row)

        # Batch predict for all groups at once
        X_batch = pd.DataFrame(rows).reindex(columns=expected_feature_cols, fill_value=0).astype(float)
        preds_batch = model.predict(X_batch)

        for i, gid in enumerate(group_ids):
            info = group_data[gid]

            if len(preds_batch.shape) > 1 and preds_batch.shape[1] > 1:
                predictions = {
                    target: max(0.0, float(np.expm1(preds_batch[i, j])))
                    for j, target in enumerate(target_cols)
                }
            else:
                predictions = {'total_lc': max(0.0, float(np.expm1(preds_batch[i])))}
                for target in target_cols:
                    if target not in predictions:
                        predictions[target] = 0.0

            pred_total_lc   = predictions.get('total_lc', 0)
            pred_new_ar     = predictions.get('new_ar', 0)
            pred_ar_cleared = predictions.get('ar_cleared', 0)

            aging_pcts = info['aging_pcts']
            record = {
                "date":             d.date(),
                gkey:               gid,
                "pred_total_lc":    pred_total_lc,
                "pred_new_ar":      pred_new_ar,
                "pred_ar_cleared":  pred_ar_cleared,
                "pred_to_0_days":              pred_total_lc * aging_pcts.get('to_0_days', 0),
                "pred_between_1_30_days":      pred_total_lc * aging_pcts.get('between_1_30_days', 0),
                "pred_between_31_60_days":     pred_total_lc * aging_pcts.get('between_31_60_days', 0),
                "pred_between_61_90_days":     pred_total_lc * aging_pcts.get('between_61_90_days', 0),
                "pred_between_91_120_days":    pred_total_lc * aging_pcts.get('between_91_120_days', 0),
                "pred_over_120_days":          pred_total_lc * aging_pcts.get('over_120_days', 0),
                **info['extra'],
            }
            records.append(record)

            # Update rolling history
            for target in target_cols:
                info['hist_dict'][target].append(predictions.get(target, 0))
                info['hist_dict'][target] = info['hist_dict'][target][-30:]

    # ── Build output DataFrame ─────────────────────────────────────────────
    out_df = pd.DataFrame(records)
    out_df["forecast_date"] = fc_start
    out_df["model_type"] = str(model_type)

    print(f"\n📊 Forecast Summary:")
    print(f"   Total records: {len(out_df)}")
    if len(out_df) > 0:
        for col_name in ["pred_total_lc", "pred_new_ar", "pred_ar_cleared"]:
            if col_name in out_df.columns:
                print(f"   {col_name}: min={out_df[col_name].min():.2f}, "
                      f"mean={out_df[col_name].mean():.2f}, "
                      f"max={out_df[col_name].max():.2f}")

    # ── Write to Snowflake ─────────────────────────────────────────────────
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

        print("⚠️ Snowflake token expired, reconnecting and retrying...")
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
