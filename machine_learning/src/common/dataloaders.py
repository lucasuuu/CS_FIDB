# src/common/dataloaders.py
from typing import Optional
from snowflake.snowpark import Session

def load_view(session: Session, view_name: str):
    print(f"[Snowflake] Loading view: {view_name}")
    return session.table(view_name)

def load_table(session: Session, full_name: str):
    print(f"[Snowflake] Loading table: {full_name}")
    return session.table(full_name)

def ensure_context(session: Session, database: Optional[str] = None, schema: Optional[str] = None):
    if database:
        session.sql(f"USE DATABASE {database}").collect()
    if schema:
        session.sql(f"USE SCHEMA {schema}").collect()