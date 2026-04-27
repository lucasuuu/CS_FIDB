import pandas as pd
from pandas.tseries.offsets import MonthEnd
import re


def _render_group_id(row, template):
    s = template
    for var in re.findall(r'\{\{(\w+)\}\}', s):
        s = s.replace(f"{{{{{var}}}}}", str(row.get(var, "")))
    return s


def _add_time_features(df, time_parts):
    if time_parts.get("year", True):
        df["year"] = df["date"].dt.year
    if time_parts.get("month", True):
        df["month"] = df["date"].dt.month
    if time_parts.get("dayofweek", True):
        df["dayofweek"] = df["date"].dt.dayofweek
    if time_parts.get("dayofmonth", True):
        df["dayofmonth"] = df["date"].dt.day
    if time_parts.get("weekofyear", True):
        df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    if time_parts.get("iso_week", False):
        df["iso_week"] = df["date"].dt.isocalendar().week.astype(int)
    df["days_to_month_end"] = (df["date"] + MonthEnd(0) - df["date"]).dt.days
    df["is_last_7_days"] = (df["days_to_month_end"] <= 6).astype(int)
    df["is_first_7_days"] = (df["date"].dt.day <= 7).astype(int)
    return df


def build_features(snowpark_df, cfg) -> pd.DataFrame:
    print("Building features (fine-grain: total_lc)...")
    fcfg = getattr(cfg, "features", {})
    select_cols = fcfg.get("select_cols", [])
    rename_map  = fcfg.get("rename_map", {})
    agg_map     = fcfg.get("agg_map", {})
    group_cols  = fcfg.get("group_cols", ["company_code","region","subregion","customer_segment","date"])
    group_tpl   = fcfg.get("group_id_template", "{{company_code}}|{{region}}|{{subregion}}|{{customer_segment}}")
    time_parts  = fcfg.get("time_parts", {"year": True, "month": True, "dayofweek": True, "dayofmonth": True, "weekofyear": True})
    lags        = fcfg.get("lags", [1,2,3,7,14])
    rolling_ws  = fcfg.get("rolling_windows", [3,7,14])
    rolling_lag = int(fcfg.get("rolling_lag", 1))
    fillna_num  = fcfg.get("fillna_numeric", 0)
    replace_inf = bool(fcfg.get("replace_inf", True))
    clip_min    = fcfg.get("clip_min_total_lc", 0)
    target_cols = [c.lower() for c in getattr(cfg, "target_cols", ["total_lc"])]

    sp = snowpark_df
    if select_cols:
        from snowflake.snowpark.functions import col as sp_col
        sp = sp.select([sp_col(c) for c in select_cols])

    df = sp.to_pandas()

    if rename_map:
        df = df.rename(columns=rename_map)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if agg_map:
        df = df.groupby(group_cols, as_index=False).agg(agg_map)

    df["group_id"] = df.apply(_render_group_id, axis=1, template=group_tpl)
    df = _add_time_features(df, time_parts)

    df = df.sort_values(["group_id", "date"]).reset_index(drop=True)
    for target in target_cols:
        if target not in df.columns:
            continue
        for lag in lags:
            df[f"{target}_lag_{lag}"] = df.groupby("group_id")[target].shift(lag)
        for w in rolling_ws:
            df[f"{target}_roll_{w}"] = df.groupby("group_id")[target] \
                .transform(lambda s, rl=rolling_lag: s.shift(rl).rolling(w, min_periods=1).mean())

    if replace_inf:
        df = df.replace([float("inf"), float("-inf")], pd.NA)
    lag_cols = [c for c in df.columns if "_lag_" in c or "_roll_" in c]
    df[lag_cols] = df[lag_cols].fillna(fillna_num)
    if clip_min is not None:
        df["total_lc"] = df["total_lc"].fillna(0).clip(lower=clip_min)

    print(f"Fine-grain features built. Shape={df.shape}")
    return df


def build_features_coarse(snowpark_df, cfg) -> pd.DataFrame:
    """Build features for new_ar / ar_cleared at region+subregion granularity."""
    print("Building features (coarse-grain: new_ar / ar_cleared)...")
    fcfg = getattr(cfg, "features", {})
    rename_map  = fcfg.get("rename_map", {})
    time_parts  = fcfg.get("time_parts", {"year": True, "month": True, "dayofweek": True, "dayofmonth": True, "weekofyear": True})
    lags        = fcfg.get("lags", [1,2,3,7,14])
    rolling_ws  = fcfg.get("rolling_windows", [3,7,14])
    rolling_lag = int(fcfg.get("rolling_lag", 1))
    fillna_num  = fcfg.get("fillna_numeric", 0)
    replace_inf = bool(fcfg.get("replace_inf", True))

    coarse_group_cols    = cfg.coarse_group_cols          # e.g. [region, subregion, date]
    coarse_group_tpl     = cfg.coarse_group_id_template   # e.g. "{{region}}|{{subregion}}"
    coarse_target_cols   = cfg.coarse_target_cols         # e.g. [new_ar, ar_cleared]

    # Select only the columns we need from Snowpark
    select_cols = fcfg.get("select_cols", [])
    sp = snowpark_df
    if select_cols:
        from snowflake.snowpark.functions import col as sp_col
        sp = sp.select([sp_col(c) for c in select_cols])

    df = sp.to_pandas()

    if rename_map:
        df = df.rename(columns=rename_map)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Aggregate only new_ar / ar_cleared at coarse level
    coarse_agg = {t: "sum" for t in coarse_target_cols if t in df.columns}
    df = df.groupby(coarse_group_cols, as_index=False).agg(coarse_agg)

    df["group_id"] = df.apply(_render_group_id, axis=1, template=coarse_group_tpl)
    df = _add_time_features(df, time_parts)

    df = df.sort_values(["group_id", "date"]).reset_index(drop=True)
    for target in coarse_target_cols:
        if target not in df.columns:
            continue
        for lag in lags:
            df[f"{target}_lag_{lag}"] = df.groupby("group_id")[target].shift(lag)
        for w in rolling_ws:
            df[f"{target}_roll_{w}"] = df.groupby("group_id")[target] \
                .transform(lambda s, rl=rolling_lag: s.shift(rl).rolling(w, min_periods=1).mean())

    if replace_inf:
        df = df.replace([float("inf"), float("-inf")], pd.NA)
    lag_cols = [c for c in df.columns if "_lag_" in c or "_roll_" in c]
    df[lag_cols] = df[lag_cols].fillna(fillna_num)

    print(f"Coarse-grain features built. Shape={df.shape}")
    return df