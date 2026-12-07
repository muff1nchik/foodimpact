"""Хранилище гостевого демо. У каждой сессии своя схема с обычными моделями и seed."""

import os
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from secrets import token_urlsafe

from fastapi import HTTPException, Request, Response
from sqlalchemy import Column, Connection, DateTime, MetaData, String, Table, delete, func, select, text
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from app import config
from app.db import engine_for, new_session
from app.models import Base
from app.seed import seed

COOKIE = "foodimpact_guest"
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
REGISTRY = Table(
    "guest_sessions",
    MetaData(schema="public"),
    Column("token_hash", String(64), primary_key=True),
    Column("expires_at", DateTime(timezone=True), nullable=False),
)
# Одна блокировка создания и удаления для всех процессов API, включая перезапуски.
PROVISION_LOCK = 482310776321


def enabled() -> bool:
    return os.getenv("GUEST_MODE") == "1"


def request_key(request: Request) -> str | None:
    token = request.cookies.get(COOKIE, "")
    return sha256(token.encode("ascii")).hexdigest() if TOKEN.fullmatch(token) else None


def schema_name(key: str) -> str:
    # Имя схемы формируется из серверного хеша, который уже найден в реестре.
    return "guest_" + key[:48]


def valid_session(key: str):
    return select(REGISTRY.c.token_hash).where(
        REGISTRY.c.token_hash == key, REGISTRY.c.expires_at > datetime.now(UTC)
    )


def scoped_session(connection: Connection, key: str) -> Session:
    return Session(
        bind=connection.execution_options(schema_translate_map={None: schema_name(key)}),
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )


def open_session(request: Request) -> Response:
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    if not enabled():
        return response

    # Запрос инициализации браузер отправляет со своего origin с пользовательским заголовком.
    if request.headers.get("X-Demo-Session") != "open":
        raise HTTPException(403, "guest_bootstrap_required")

    key = request_key(request)
    engine = engine_for(config.database_url())
    with engine.begin() as connection:
        if key is not None and connection.scalar(valid_session(key)) is not None:
            return response

        connection.execute(text("SELECT pg_advisory_xact_lock(:lock)"), {"lock": PROVISION_LOCK})
        now = datetime.now(UTC)
        stale = list(connection.scalars(
            select(REGISTRY.c.token_hash).where(REGISTRY.c.expires_at <= now)
            .with_for_update(skip_locked=True)
        ))
        for expired in stale:
            connection.execute(DropSchema(schema_name(expired), cascade=True))
        if stale:
            connection.execute(delete(REGISTRY).where(REGISTRY.c.token_hash.in_(stale)))

        limit = int(os.getenv("GUEST_SESSION_LIMIT", "40"))
        ttl = int(os.getenv("GUEST_SESSION_TTL_SECONDS", "86400"))
        if ttl < 1 or limit < 1:
            raise ValueError("Для гостевого режима нужны положительные срок жизни и лимит")
        # Выходим из транзакции до ответа с ошибкой, чтобы сохранить удаление истёкших схем.
        available = connection.execute(select(func.count()).select_from(REGISTRY)).scalar_one() < limit
        if available:
            token = token_urlsafe(32)
            key = sha256(token.encode("ascii")).hexdigest()
            connection.execute(CreateSchema(schema_name(key)))
            with scoped_session(connection, key) as session:
                Base.metadata.create_all(session.connection())
                seed(session)
            connection.execute(REGISTRY.insert(), {"token_hash": key, "expires_at": now + timedelta(seconds=ttl)})

    if not available:
        raise HTTPException(503, "guest_sessions_full")
    response.set_cookie(
        COOKIE,
        token,
        max_age=ttl,
        secure=os.getenv("GUEST_COOKIE_SECURE") == "1" or request.url.scheme == "https",
        httponly=True,
        samesite="lax",
        path="/api",
    )
    return response


def request_session(request: Request, response: Response) -> Iterator[Session]:
    if not enabled():
        with new_session() as session:
            yield session
        return

    response.headers["Cache-Control"] = "no-store"
    key = request_key(request)
    if key is None:
        raise HTTPException(428, "guest_session_required")
    with engine_for(config.database_url()).begin() as connection:
        # KEY SHARE не мешает параллельным запросам сессии и защищает её от очистки.
        if connection.scalar(valid_session(key).with_for_update(read=True, key_share=True)) is None:
            raise HTTPException(428, "guest_session_required")
        with scoped_session(connection, key) as session:
            yield session
