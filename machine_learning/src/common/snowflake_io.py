# src/common/snowflake_io.py
from snowflake.snowpark import Session
import pandas as pd

def write_pandas_df(session: Session, df: pd.DataFrame, *, database: str, schema: str,
                    table: str, overwrite: bool = False, auto_create: bool = True):
    print(f"[Snowflake] write_pandas -> {database}.{schema}.{table} "
          f"(rows={len(df)}, overwrite={overwrite}, auto_create={auto_create})")
    return session.write_pandas(
        df,
        table_name=table,
        database=database,
        schema=schema,
        overwrite=overwrite,
        auto_create_table=auto_create
    )