import os
import yaml
from snowflake.snowpark import Session
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import serialization
import base64

def get_snowpark_session():
    """
    Creates and returns a Snowpark session using credentials from config.yaml.
    """
    with open("pipelines/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    sf = config["snowflake"]

    connection_parameters = {
        "account": sf["account"],
        "user": sf["user"],
        "warehouse": sf["warehouse"],
        "database": sf["database"],
        "schema": sf["schema"],
        "role": sf["role"],
        "client_session_keep_alive": True,
        "private_key": get_private_key_smart(
            key_path=sf.get("private_key_path"),
            passphrase=sf.get("private_key_passphrase"),
        ),
    }

    return Session.builder.configs(connection_parameters).create()


def _pem_to_der_private_key_bytes(pem_bytes: bytes, passphrase: str | None):
    """
    Load PEM private key and return DER PKCS8 bytes for Snowpark.
    """
    p_key = serialization.load_pem_private_key(
        pem_bytes,
        password=passphrase.encode() if passphrase else None,
        backend=default_backend(),
    )

    return p_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def get_private_key_smart(key_path: str | None, passphrase: str | None):
    """
    Smart key loader:
    1) If running on Databricks and DBFS key exists -> use it
    2) If running on Databricks and secret exists (base64 PEM) -> use it
    3) Else fallback to local file path from config
    """
    # --- (A) Databricks: DBFS file (your current TEMP approach) ---
    dbfs_candidate = "/dbfs/FileStore/secrets/snowflake_key.p8"
    if os.path.exists(dbfs_candidate):
        with open(dbfs_candidate, "rb") as f:
            return _pem_to_der_private_key_bytes(f.read(), passphrase)

    # --- (B) Databricks: Secret (FINAL approach, if IT later provides it) ---
    # Store PEM content as base64 in secret (recommended).
    try:
        # dbutils only exists on Databricks
        key_b64 = dbutils.secrets.get(scope="snowflake", key="private_key_b64")
        pem_bytes = base64.b64decode(key_b64)
        return _pem_to_der_private_key_bytes(pem_bytes, passphrase)
    except Exception:
        pass

    # --- (C) Local fallback: path from config.yaml ---
    if not key_path:
        raise ValueError("No private key source found: DBFS/Secret not available and key_path is empty.")

    with open(os.path.expanduser(key_path), "rb") as f:
        return _pem_to_der_private_key_bytes(f.read(), passphrase)