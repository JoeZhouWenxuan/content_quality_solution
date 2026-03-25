import os


class Settings:
    base_url: str = os.getenv("OPENAI_BASE_URL", "")
    api_key: str = os.getenv("OPENAI_API_KEY", "")
    model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    timeout_seconds: int = int(os.getenv("OPENAI_TIMEOUT_SECONDS", "120"))
    temperature: float = float(os.getenv("OPENAI_TEMPERATURE", "0"))


SETTINGS = Settings()
