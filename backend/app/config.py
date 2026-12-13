from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    app_access_password: str = ""
    public_demo: bool = False
    semantic_scholar_api_key: str = ""
    chroma_path: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    embedding_cache_dir: str = "./data/huggingface"
    hf_hub_offline: bool = False
    mlflow_tracking_uri: str = "sqlite:///./mlflow.db"
    frontend_origin: str = "http://localhost:5173"
    max_upload_mb: int = 30

    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parents[2] / ".env",
                                     extra="ignore", case_sensitive=False)

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
