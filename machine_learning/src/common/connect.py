import os
import yaml
from snowflake.snowpark import Session
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import serialization


# -------------------------
# Runtime helpers
# -------------------------
def _is_databricks() -> bool:
    return (
        "DATABRICKS_RUNTIME_VERSION" in os.environ
        or "DB_HOME" in os.environ
        or os.path.exists("/databricks")
        or os.path.exists("/dbfs")
    )


def _machine_learning_dir() -> str:
    """
    connect.py is located at:
      machine_learning/src/common/connect.py

    So machine_learning dir is:
      .. / ..  (from common -> src -> machine_learning)
    """
    here = os.path.dirname(os.path.abspath(__file__))  # .../machine_learning/src/common
    return os.path.abspath(os.path.join(here, "..", ".."))  # ✅ to .../machine_learning


def _load_config() -> dict:
    cfg_path = os.path.join(_machine_learning_dir(), "pipelines", "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# -------------------------
# Key helpers
# -------------------------
def _normalize_passphrase(pp):
    """
    Normalize passphrase values coming from YAML:
    - None / "" / "null" / "NULL" / whitespace => None
    - otherwise => stripped string
    """
    if pp is None:
        return None
    if isinstance(pp, str):
        s = pp.strip()
        if s == "" or s.lower() == "null":
            return None
        return s
    # if someone passed non-str, keep as-is but try to cast
    return str(pp).strip() or None


def _pem_to_der_private_key_bytes(pem_bytes: bytes, passphrase: str | None) -> bytes:
    """
    Convert PEM private key to DER PKCS8 bytes for Snowpark.

    Robust behavior:
    - If key is NOT encrypted: always load with password=None (internal examples use password=None). [1](https://healthineers.sharepoint.com/teams/KnowledgebaseSDTBAnalysts/Shared%20Documents/Snowflake/Supported%20Tools/Data%20Access%20from%20Databricks%20-%20Overview.pdf?web=1)
    - If key IS encrypted: load with provided password (if missing -> raise clear error).
    - If passphrase is mistakenly provided for non-encrypted key, we auto-ignore it.
    """
    passphrase = _normalize_passphrase(passphrase)

    # Fast hint: header contains ENCRYPTED => likely needs password
    header_is_encrypted = b"ENCRYPTED" in pem_bytes[:200]

    # 1) Try load WITHOUT password first (works for non-encrypted keys)
    try:
        p_key = serialization.load_pem_private_key(
            pem_bytes,
            password=None,
            backend=default_backend(),
        )
    except TypeError as e:
        # If key is encrypted, cryptography usually complains that password is required
        # We'll handle below.
        p_key = None
        err = e
    else:
        err = None

    if p_key is None:
        # 2) If it seems encrypted, require passphrase
        if passphrase is None:
            raise TypeError(
                "Private key appears to be encrypted, but no passphrase was provided. "
                "Set snowflake.private_key_passphrase in pipelines/config.yaml."
            ) from err

        # 3) Try load WITH password
        try:
            p_key = serialization.load_pem_private_key(
                pem_bytes,
                password=passphrase.encode(),
                backend=default_backend(),
            )
        except TypeError as e2:
            # 4) Special case you hit: password provided but key is NOT encrypted
            # This can happen if header_is_encrypted detection is wrong or key format odd.
            # In that case, retry with None.
            msg = str(e2).lower()
            if "not encrypted" in msg:
                p_key = serialization.load_pem_private_key(
                    pem_bytes,
                    password=None,
                    backend=default_backend(),
                )
            else:
                raise

    return p_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _read_key_bytes_from_dbfs(sf: dict) -> bytes:
    """
    Scheme A on Databricks: read from DBFS mount path.
    open() needs /dbfs/..., not dbfs:/...
    """
    dbfs_path = sf.get("dbfs_key_path") or "/dbfs/FileStore/secrets/snowflake_key.p8"
    candidates = [dbfs_path]

    if isinstance(dbfs_path, str) and dbfs_path.startswith("dbfs:/"):
        candidates.append("/dbfs/" + dbfs_path.replace("dbfs:/", "", 1))

    for p in candidates:
        if os.path.exists(p):
            with open(p, "rb") as f:
                return f.read()

    raise FileNotFoundError(f"[Databricks] DBFS key file not found. Tried: {candidates}")


def _read_key_bytes_from_local(sf: dict) -> bytes:
    """
    Local VS Code: read from machine_learning/<private_key_path>
    """
    key_path = sf.get("private_key_path") or "secrets/snowflake_key.p8"
    if not os.path.isabs(key_path):
        key_path_abs = os.path.join(_machine_learning_dir(), key_path)
    else:
        key_path_abs = os.path.expanduser(key_path)

    if not os.path.exists(key_path_abs):
        raise FileNotFoundError(
            f"[Local] Private key file not found: {key_path_abs}\n"
            f"Hint: put it at machine_learning/{key_path} (and keep it out of git)."
        )

    with open(key_path_abs, "rb") as f:
        return f.read()


def get_private_key_smart(sf: dict) -> bytes:
    """
    Unified loader:
    - Databricks -> DBFS file
    - Local -> local secrets file
    Then converts PEM to DER bytes for Snowpark.
    """
    passphrase = sf.get("private_key_passphrase")
    if _is_databricks():
        pem = _read_key_bytes_from_dbfs(sf)
    else:
        pem = _read_key_bytes_from_local(sf)

    return _pem_to_der_private_key_bytes(pem, passphrase)


# -------------------------
# Public API
# -------------------------
def get_snowpark_session():
    config = _load_config()
    sf = config["snowflake"]

    connection_parameters = {
        "account": sf["account"],
        "user": sf["user"],
        "warehouse": sf["warehouse"],
        "database": sf["database"],
        "schema": sf["schema"],
        "role": sf["role"],
        "client_session_keep_alive": True,
        "private_key": get_private_key_smart(sf),
    }

    return Session.builder.configs(connection_parameters).create()