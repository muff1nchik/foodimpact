"""Тесты идут на настоящем PostgreSQL в отдельной базе *_test."""

import os
from datetime import timedelta

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

TEST_URL = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://foodimpact:foodimpact@127.0.0.1:54329/foodimpact_test",
)
if not make_url(TEST_URL).database.endswith("_test"):
    raise RuntimeError("TEST_DATABASE_URL должен указывать на базу с суффиксом _test")
os.environ["DATABASE_URL"] = TEST_URL
os.environ["APP_NOW"] = "2026-12-05T09:00:00+03:00"

from app import config  # noqa: E402
from app.db import engine_for, new_session  # noqa: E402
from app.main import app  # noqa: E402
from app.seed import seed  # noqa: E402

STORE = {"X-Demo-Token": "demo-store-1"}
OTHER_STORE = {"X-Demo-Token": "demo-store-2"}
FUND = {"X-Demo-Token": "demo-fund"}


def family(n: int) -> dict:
    return {"X-Demo-Token": f"demo-hh-{n}"}


@pytest.fixture(scope="session", autouse=True)
def database():
    url = make_url(TEST_URL)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        if not c.scalar(text("SELECT 1 FROM pg_database WHERE datname=:n"), {"n": url.database}):
            c.execute(text(f'CREATE DATABASE "{url.database}"'))
    admin.dispose()


@pytest.fixture
def client(database):
    engine_for(TEST_URL).dispose()
    with engine_for(TEST_URL).begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE"))
        c.execute(text("CREATE SCHEMA public"))
    command.upgrade(Config(os.path.join(os.path.dirname(__file__), "..", "alembic.ini")), "head")
    with new_session() as session:
        seed(session)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def handover():
    return (config.now() + timedelta(hours=24)).isoformat()


def confirm(client, batch_id, packs, headers=STORE):
    return client.post(
        f"/store/batches/{batch_id}/confirm",
        json={"packs": packs, "condition_checked": True},
        headers=headers,
    )


# Всё, кроме B-BEANS: она остаётся неподтверждённой.
CONFIRMED = {"B-MILK": 5, "B-MILK-EXPIRING": 12, "B-BREAD": 4, "B-BREAD-UNKNOWN": 8, "B-CHICKEN": 3}


def confirm_demo(client):
    for batch_id, packs in CONFIRMED.items():
        assert confirm(client, batch_id, packs).status_code == 200


def make_plan(client, handover):
    response = client.post("/fund/plans", json={"handover_at": handover}, headers=FUND)
    assert response.status_code == 201, response.text
    return response.json()


def approve(client, plan_id):
    return client.post(f"/fund/plans/{plan_id}/approve", headers=FUND)
