import yaml
from snowflake.snowpark import Session
import os

def get_snowpark_session():
    """
    Creates and returns a Snowpark session using credentials from config.yaml.
    """
    with open("pipelines/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    connection_parameters = {
        "account": config["snowflake"]["account"],
        "user": config["snowflake"]["user"],
        "warehouse": config["snowflake"]["warehouse"],
        "database": config["snowflake"]["database"],
        "schema": config["snowflake"]["schema"],
        "role": config["snowflake"]["role"],
        "private_key": get_private_key(
            config["snowflake"]["private_key_path"],
            config["snowflake"].get("private_key_passphrase")
        )
    }

    session = Session.builder.configs(connection_parameters).create()
    return session

def get_private_key(key_path, passphrase):
    """
    Reads the private key from the specified path.
    """
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import serialization

    with open(os.path.expanduser(key_path), "rb") as key:
        p_key = serialization.load_pem_private_key(
            key.read(),
            password=passphrase.encode() if passphrase else None,
            backend=default_backend()
        )

    pkb = p_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption()
    )
    return pkb
