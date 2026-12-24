from pathlib import Path
from pydantic_settings import SettingsConfigDict, BaseSettings


class Settings(BaseSettings):
    claude_api_key: str
    openai_api_key: str
    gemini_api_key: str

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent / ".env"
    )


settings = Settings()
