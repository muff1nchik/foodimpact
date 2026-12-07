from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import database_url


@lru_cache
def engine_for(url: str):
    return create_engine(url, pool_pre_ping=True)


def new_session() -> Session:
    return sessionmaker(engine_for(database_url()), expire_on_commit=False)()


def get_session():
    with new_session() as session:
        yield session
