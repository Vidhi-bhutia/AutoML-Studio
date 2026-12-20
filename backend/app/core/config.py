from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AutoML Studio"
    database_url: str = "sqlite:///./automl.db"
    secret_key: str = "local-development-secret-change-me"
    access_token_expire_minutes: int = 1440
    storage_dir: str = "./storage"
    frontend_origin: str = "http://localhost:5173"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def storage_path(self) -> Path:
        path = Path(self.storage_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
