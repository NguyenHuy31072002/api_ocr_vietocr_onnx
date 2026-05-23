from dataclasses import dataclass
from typing import Optional


@dataclass
class EnvDto:
    APP_HOST: Optional[str] = None
    APP_PORT: Optional[int] = None
    ENDPOINT_URL:  Optional[str] = None
    ACCESS_KEY_ID: Optional[str] = None
    SECURE_ACCESS_KEY: Optional[str] = None
    BUCKET_NAME: Optional[str] = None
    REGION: Optional[str] = None
    SECURE: bool = None
    PREFIX: Optional[str] = None
    MODEL_DIR: Optional[str] = None
    MINIO_CONFIG_PATH: Optional[str] = None

