import os
from datetime import datetime

DEFAULT_DB = "postgresql+psycopg://foodimpact:foodimpact@127.0.0.1:54329/foodimpact"
# Фиксированные демо-часы: сроки партий и сценарий не зависят от даты запуска.
DEFAULT_NOW = "2026-12-05T09:00:00+03:00"


def database_url() -> str:
    return os.getenv("DATABASE_URL", DEFAULT_DB)


def now() -> datetime:
    value = datetime.fromisoformat(os.getenv("APP_NOW", DEFAULT_NOW))
    if value.tzinfo is None:
        raise ValueError("APP_NOW должен содержать часовой пояс")
    return value
