# src/ar_forecast_ml/inference/forecast.py
from datetime import timedelta
import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd
from common.connect import get_snowpark_session


def _is_token_expired_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "390114" in msg or "authentication token has expired" in msg


def _safe_mean(lst, n):
    return (sum(lst[-n:]) / len(lst[-n:])) if len(lst) >= n else (sum(lst) / len(lst) if lst else 0)


def _safe_idx(lst, k, default=0):
    if not lst:
        return default
    try:
        return lst[k] if len(lst) >= abs(k) else (lst[0] if lst else default)
    except IndexError:
        return default


def _build_time_row(d):
    ts = pd.Timestamp(d)
    days_to_me = (ts + MonthEnd(0) - ts).days
    return {
        "year": d.year,
        "month": d.month,
        "dayofweek": d.weekday(),
        "dayofmonth": d.day,
        "weekofyear": int(d.isocalendar().week),
        "days_to_month_end": days_to_me,
        "is_last_7_days": int(days_to_me <= 6),
        "is_first_7_days": int(d.day <= 7),
    }


def _recursive_forecast(future_days, group_ids, group_data, models,
                         per_target_feature_cols, target_cols, lags, rolling_ws):
    """Run recursive daily forecast for a set of groups. Returns list of (date, gid, preds) tuples."""
    records = []
    for day_idx, d in enumerate(future_days):
        if day_idx % 10 == 0:
            print(f"   Day {day_idx + 1}/{len(future_days)}: {d.date()}")

        time_row = _build_time_row(d)
        rows = []
        for gid in group_ids:
            info = group_data[gid]
            row = {**time_row, **info.get('static_feats', {})}
            for target in target_cols:
                hist = info['hist_dict'][target]
                for lag in lags:
                    row[f"{target}_lag_{lag}"] = _safe_idx(hist, -lag)
                for w in rolling_ws:
                    row[f"{target}_roll_{w}"] = _safe_mean(hist, w)
            row.update(info['encoded_cats'])
            rows.append(row)

        X_batch_base = pd.DataFrame(rows)

        preds_by_target = {}
        for target in target_cols:
            feat_cols = per_target_feature_cols.get(target, [])
            X_t = X_batch_base.reindex(columns=feat_cols, fill_value=0).astype(float)
            preds_by_target[target] = np.expm1(models[target].predict(X_t)).clip(min=0)

        for i, gid in enumerate(group_ids):
            preds = {t: float(preds_by_target[t][i]) for t in target_cols}
            records.append((d.date(), gid, preds))
            for target in target_cols:
                info = group_data[gid]
                info['hist_dict'][target].append(preds[target])
                info['hist_dict'][target] = info['hist_dict'][target][-30:]

    return records


def forecast_and_write(
    session,
    models: dict,
    hist_df: pd.DataFrame,
    feature_metadata: dict,
    coarse_models: dict,
    coarse_hist_df: pd.DataFrame,
    coarse_feature_metadata: dict,
    cfg,
):
    """
    Generate daily recursive forecasts.
    - Fine-grain models predict total_lc (per original group_id).
    - Coarse models predict new_ar / ar_cleared (per region|subregion).
    - Results are joined on (region, subregion, date) before writing.
    """
    fc_start_dt = pd.to_datetime(cfg.forecast_start)
    fc_end_dt   = pd.to_datetime(cfg.forecast_end)
    days = (fc_end_dt - fc_start_dt).days + 1
    future_days = [fc_start_dt + timedelta(days=i) for i in range(days)]

    lags       = cfg.features.get("lags", [1, 2, 3, 7, 14, 28, 30])
    rolling_ws = cfg.features.get("rolling_windows", [3, 7, 14])

    print(f"📅 Forecasting: {fc_start_dt.date()} -> {fc_end_dt.date()} ({len(future_days)} days)")
    print(f"🎯 Target: {cfg.database}.{cfg.schema}.{cfg.target_table}")

    # ── Fine-grain setup ───────────────────────────────────────────────────
    fine_target_cols        = feature_metadata.get('target_cols', ['total_lc'])
    fine_cat_features       = feature_metadata.get('categorical_features', [])
    fine_per_target_feats   = feature_metadata.get('per_target_feature_cols', {})
    fine_encoder            = feature_metadata.get('target_encoder')

    hist_df = hist_df.copy()
    hist_df["date"] = pd.to_datetime(hist_df["date"], errors="coerce")
    hist_df = hist_df.dropna(subset=["date"])
    hist_df = hist_df.loc[hist_df["date"] < fc_start_dt].sort_values("date").reset_index(drop=True)
    if hist_df.empty:
        raise ValueError(f"No fine-grain historical data before {fc_start_dt.date()}")

    aging_cols = ['to_0_days', 'between_1_30_days', 'between_31_60_days',
                  'between_61_90_days', 'between_91_120_days', 'over_120_days']
    has_aging = all(c in hist_df.columns for c in aging_cols)

    fine_group_ids = sorted(hist_df["group_id"].unique())
    print(f"📊 Fine-grain groups: {len(fine_group_ids)}")

    fine_group_data = {}
    for gid, g in hist_df.groupby("group_id"):
        g = g.sort_values("date")
        last = g.iloc[-1]
        cat_values = {c: last.get(c, 'missing') for c in fine_cat_features}

        hist_dict = {t: list(g[t].tail(30)) if t in g.columns else [0] * 30
                     for t in fine_target_cols}

        if has_aging and 'total_lc' in g.columns:
            recent = g.tail(90)
            lc_sum = recent["total_lc"].sum()
            if lc_sum > 0 and len(recent) >= 30:
                aging_pcts = {c: recent[c].sum() / lc_sum for c in aging_cols}
            else:
                aging_pcts = {'to_0_days': 0.35, 'between_1_30_days': 0.30,
                              'between_31_60_days': 0.20, 'between_61_90_days': 0.10,
                              'between_91_120_days': 0.03, 'over_120_days': 0.02}
            total_pct = sum(aging_pcts.values())
            if total_pct > 0:
                aging_pcts = {c: v / total_pct for c, v in aging_pcts.items()}
        else:
            aging_pcts = {c: 1.0 / len(aging_cols) for c in aging_cols}

        fine_group_data[gid] = {
            'cat_values': cat_values,
            'hist_dict': hist_dict,
            'aging_pcts': aging_pcts,
            'static_feats': {
                "if_special_gl": last.get("if_special_gl", 0),
                "if_applicant":  last.get("if_applicant", 0),
                "low_gl_acc":    last.get("low_gl_acc", 0),
                "if_bp":         last.get("if_bp", 0),
                "if_kam":        last.get("if_kam", 0),
                "if_eam":        last.get("if_eam", 0),
                "if_csbp":       last.get("if_csbp", 0),
            },
            'extra': {c: last.get(c) for c in
                      ["region", "subregion", "customer_segment", "biz_type", "cs_bp", "kam_group"]
                      if c in last.index},
        }

    if fine_encoder is not None and fine_cat_features:
        cat_df = pd.DataFrame([fine_group_data[gid]['cat_values'] for gid in fine_group_ids])
        encoded = fine_encoder.transform(cat_df)
        for i, gid in enumerate(fine_group_ids):
            fine_group_data[gid]['encoded_cats'] = {
                c: encoded[c].values[i] for c in fine_cat_features if c in encoded.columns
            }
    else:
        for gid in fine_group_ids:
            fine_group_data[gid]['encoded_cats'] = {}

    # ── Coarse setup ───────────────────────────────────────────────────────
    coarse_target_cols      = coarse_feature_metadata.get('target_cols', ['new_ar', 'ar_cleared'])
    coarse_cat_features     = coarse_feature_metadata.get('categorical_features', [])
    coarse_per_target_feats = coarse_feature_metadata.get('per_target_feature_cols', {})
    coarse_encoder          = coarse_feature_metadata.get('target_encoder')

    coarse_hist_df = coarse_hist_df.copy()
    coarse_hist_df["date"] = pd.to_datetime(coarse_hist_df["date"], errors="coerce")
    coarse_hist_df = coarse_hist_df.dropna(subset=["date"])
    coarse_hist_df = coarse_hist_df.loc[coarse_hist_df["date"] < fc_start_dt].sort_values("date").reset_index(drop=True)
    if coarse_hist_df.empty:
        raise ValueError(f"No coarse historical data before {fc_start_dt.date()}")

    coarse_group_ids = sorted(coarse_hist_df["group_id"].unique())
    print(f"📊 Coarse groups: {len(coarse_group_ids)}")

    coarse_group_data = {}
    for gid, g in coarse_hist_df.groupby("group_id"):
        g = g.sort_values("date")
        last = g.iloc[-1]
        cat_values = {c: last.get(c, 'missing') for c in coarse_cat_features}
        hist_dict = {t: list(g[t].tail(30)) if t in g.columns else [0] * 30
                     for t in coarse_target_cols}
        coarse_group_data[gid] = {
            'cat_values': cat_values,
            'hist_dict': hist_dict,
            'static_feats': {},
            'extra': {c: last.get(c) for c in ["region", "subregion"] if c in last.index},
        }

    if coarse_encoder is not None and coarse_cat_features:
        cat_df = pd.DataFrame([coarse_group_data[gid]['cat_values'] for gid in coarse_group_ids])
        encoded = coarse_encoder.transform(cat_df)
        for i, gid in enumerate(coarse_group_ids):
            coarse_group_data[gid]['encoded_cats'] = {
                c: encoded[c].values[i] for c in coarse_cat_features if c in encoded.columns
            }
    else:
        for gid in coarse_group_ids:
            coarse_group_data[gid]['encoded_cats'] = {}

    # ── Run fine-grain forecast ────────────────────────────────────────────
    print("\n🔮 Running fine-grain forecast (total_lc)...")
    fine_records = _recursive_forecast(
        future_days, fine_group_ids, fine_group_data,
        models, fine_per_target_feats, fine_target_cols, lags, rolling_ws
    )

    # ── Run coarse forecast ────────────────────────────────────────────────
    print("\n🔮 Running coarse forecast (new_ar / ar_cleared)...")
    coarse_records = _recursive_forecast(
        future_days, coarse_group_ids, coarse_group_data,
        coarse_models, coarse_per_target_feats, coarse_target_cols, lags, rolling_ws
    )

    # ── Build fine-grain output df ─────────────────────────────────────────
    fine_rows = []
    for d, gid, preds in fine_records:
        info = fine_group_data[gid]
        pred_total_lc = preds.get('total_lc', 0)
        aging_pcts = info['aging_pcts']
        row = {
            "date": d,
            "group_id": gid,
            "pred_total_lc": pred_total_lc,
            "pred_to_0_days":           pred_total_lc * aging_pcts.get('to_0_days', 0),
            "pred_between_1_30_days":   pred_total_lc * aging_pcts.get('between_1_30_days', 0),
            "pred_between_31_60_days":  pred_total_lc * aging_pcts.get('between_31_60_days', 0),
            "pred_between_61_90_days":  pred_total_lc * aging_pcts.get('between_61_90_days', 0),
            "pred_between_91_120_days": pred_total_lc * aging_pcts.get('between_91_120_days', 0),
            "pred_over_120_days":       pred_total_lc * aging_pcts.get('over_120_days', 0),
            **info['extra'],
        }
        fine_rows.append(row)

    out_df = pd.DataFrame(fine_rows)

    # ── Build coarse output df ─────────────────────────────────────────────
    coarse_rows = []
    for d, gid, preds in coarse_records:
        info = coarse_group_data[gid]
        row = {"date": d, **info['extra']}
        for t in coarse_target_cols:
            row[f"pred_{t}"] = preds.get(t, 0)
        coarse_rows.append(row)

    coarse_df = pd.DataFrame(coarse_rows)

    # ── Join coarse predictions onto fine-grain df ─────────────────────────
    out_df = out_df.merge(coarse_df, on=["date", "region", "subregion"], how="left")

    # Fill any unmatched rows with 0
    for t in coarse_target_cols:
        col = f"pred_{t}"
        if col in out_df.columns:
            out_df[col] = out_df[col].fillna(0)

    out_df["forecast_date"] = cfg.forecast_start
    out_df["model_type"] = str({**cfg.target_model_types, **cfg.coarse_target_model_types})

    print(f"\n📊 Forecast Summary:")
    print(f"   Total records: {len(out_df)}")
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
            table_name=cfg.target_table,
            database=cfg.database,
            schema=cfg.schema,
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
                table_name=cfg.target_table,
                database=cfg.database,
                schema=cfg.schema,
                auto_create_table=True,
                overwrite=False,
            )
            print("✅ Forecast completed after re-authentication retry!")
        finally:
            try:
                retry_session.close()
            except Exception as close_err:
                print(f"⚠️ Retry session close warning: {close_err}")
