from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from conftest import (
    FUND,
    OTHER_STORE,
    STORE,
    approve,
    confirm,
    confirm_demo,
    family,
    make_plan,
)

from app import config


def state(client):
    return (
        client.get("/fund/budget", headers=FUND).json(),
        client.get("/store/batches", headers=STORE).json(),
        [client.get("/household/set", headers=family(n)).json() for n in range(1, 5)],
    )


def set_budget(client, total):
    return client.put("/fund/budget", json={"total_kopecks": total}, headers=FUND)


def batch_ids(plan):
    return {l["batch_id"] for l in plan["lines"] if l["source"] == "batch"}


def exclusion(plan, batch_id, household_id=None):
    return next(
        (e["reasons"] for e in plan["exclusions"] if e["batch_id"] == batch_id and e["household_id"] == household_id),
        [],
    )


def test_unconfirmed_expired_and_unknown_batches_are_excluded(client, handover):
    confirm_demo(client)
    plan = make_plan(client, handover)
    assert not batch_ids(plan) & {"B-BEANS", "B-MILK-EXPIRING", "B-BREAD-UNKNOWN", "B-OTHER-BUCKWHEAT"}
    assert "not_confirmed" in exclusion(plan, "B-BEANS")
    assert exclusion(plan, "B-MILK-EXPIRING") == ["expired_by_handover"]
    assert exclusion(plan, "B-BREAD-UNKNOWN") == ["allergens_unknown"]


def test_expiry_exactly_at_handover_is_excluded(client):
    confirm(client, "B-MILK-EXPIRING", 12)
    expiry = config.now() + timedelta(hours=12)
    assert "B-MILK-EXPIRING" not in batch_ids(make_plan(client, expiry.isoformat()))
    earlier = (expiry - timedelta(minutes=1)).isoformat()
    assert "B-MILK-EXPIRING" in batch_ids(make_plan(client, earlier))


def test_allergens_and_storage_for_batches_and_purchases(client, handover):
    confirm_demo(client)
    set_budget(client, 10_000_000)
    plan = make_plan(client, handover)
    got = {}
    for line in plan["lines"]:
        got.setdefault(line["household_id"], set()).add(line["sku_id"])
    assert "milk" not in got["hh-2"]  # аллергия на молоко
    assert not got["hh-3"] & {"milk", "chicken"}  # нет холодильника
    assert not got["hh-4"] & {"bread", "oat-drink"}  # аллергия на глютен
    assert exclusion(plan, "B-MILK", "hh-2") == ["allergen_conflict"]
    assert exclusion(plan, "B-CHICKEN", "hh-3") == ["no_fridge"]
    assert {(d["household_id"], d["category"], d["reason"]) for d in plan["deficits"]} == {
        ("hh-4", "bread", "no_safe_product")
    }
    approve(client, plan["id"])
    bread = next(n for n in client.get("/household/set", headers=family(4)).json()["needs"] if n["category"] == "bread")
    assert bread["reason"] == "no_safe_product" and bread["purchase_options"] == []


def test_zero_budget_buys_nothing(client, handover):
    confirm_demo(client)
    assert set_budget(client, 0).status_code == 200
    plan = make_plan(client, handover)
    assert plan["purchase_total_kopecks"] == 0
    assert {l["source"] for l in plan["lines"]} == {"batch"}


def test_repeated_approval_does_not_charge_twice(client, handover):
    confirm_demo(client)
    plan = make_plan(client, handover)
    assert approve(client, plan["id"]).status_code == 200
    snapshot = state(client)
    again = approve(client, plan["id"])
    assert again.status_code == 200 and again.json()["already_approved"] is True
    assert state(client) == snapshot


def test_concurrent_approval_of_same_plan(client, handover):
    confirm_demo(client)
    plan = make_plan(client, handover)
    with ThreadPoolExecutor(8) as pool:
        responses = list(pool.map(lambda _: approve(client, plan["id"]), range(8)))
    assert [r.status_code for r in responses] == [200] * 8
    assert sum(not r.json()["already_approved"] for r in responses) == 1
    assert client.get("/fund/budget", headers=FUND).json()["spent_kopecks"] == plan["purchase_total_kopecks"]
    used = sum(l["packs"] for l in plan["lines"] if l["batch_id"] == "B-MILK")
    milk = next(b for b in state(client)[1] if b["id"] == "B-MILK")
    assert milk["available_packs"] == 5 - used


def test_concurrent_competing_plans(client, handover):
    confirm_demo(client)
    plans = [make_plan(client, handover) for _ in range(2)]
    with ThreadPoolExecutor(2) as pool:
        responses = list(pool.map(lambda p: approve(client, p["id"]), plans))
    assert sorted(r.status_code for r in responses) == [200, 409]
    budget = client.get("/fund/budget", headers=FUND).json()
    assert budget["spent_kopecks"] == plans[0]["purchase_total_kopecks"]


def test_next_plan_uses_only_remaining_needs_stock_and_budget(client, handover):
    confirm_demo(client)
    first = make_plan(client, handover)
    approve(client, first["id"])
    set_budget(client, 10_000_000)
    second = make_plan(client, handover)
    assert approve(client, second["id"]).status_code == 200
    for n in range(1, 5):
        needs = client.get("/household/set", headers=family(n)).json()["needs"]
        assert all(0 <= x["covered_packs"] <= x["required_packs"] for x in needs)


def assert_stale(client, plan, code):
    snapshot = state(client)
    response = approve(client, plan["id"])
    assert response.status_code == 409, response.text
    assert code in {d["code"] for d in response.json()["details"]}
    assert state(client) == snapshot


def test_budget_reduced_after_calculation(client, handover):
    confirm_demo(client)
    plan = make_plan(client, handover)
    set_budget(client, plan["purchase_total_kopecks"] - 1)
    assert_stale(client, plan, "budget_exceeded")


def test_batch_withdrawn_after_calculation(client, handover):
    confirm_demo(client)
    plan = make_plan(client, handover)
    client.post("/store/batches/B-MILK/withdraw", headers=STORE)
    assert_stale(client, plan, "not_confirmed")


def test_stock_reduced_after_calculation(client, handover):
    confirm_demo(client)
    plan = make_plan(client, handover)
    client.post("/store/batches/B-MILK/withdraw", headers=STORE)
    confirm(client, "B-MILK", 1)
    assert_stale(client, plan, "insufficient_stock")


def test_price_changed_after_calculation(client, handover):
    from app.db import new_session
    from app.models import Offer

    plan = make_plan(client, handover)
    sku = next(l["sku_id"] for l in plan["lines"] if l["source"] == "purchase")
    with new_session() as s:
        s.get(Offer, sku).price_kopecks += 1
        s.commit()
    assert_stale(client, plan, "price_changed")


def test_handover_passed_before_approval(client, handover, monkeypatch):
    confirm_demo(client)
    plan = make_plan(client, handover)
    monkeypatch.setenv("APP_NOW", "2026-12-07T09:00:00+03:00")
    assert_stale(client, plan, "handover_in_past")


def test_budget_cannot_drop_below_spent(client, handover):
    plan = make_plan(client, handover)
    approve(client, plan["id"])
    assert set_budget(client, 0).status_code == 409


def test_confirmation_rules(client, monkeypatch):
    assert confirm(client, "B-MILK", 41).status_code == 422
    assert confirm(client, "B-MILK", 0).status_code == 422
    assert confirm(client, "B-MILK", 1.5).status_code == 422
    unchecked = client.post("/store/batches/B-MILK/confirm", json={"packs": 1, "condition_checked": False}, headers=STORE)
    assert unchecked.status_code == 422
    assert confirm(client, "B-MILK", 5).status_code == 200
    assert confirm(client, "B-MILK", 40).status_code == 409
    monkeypatch.setenv("APP_NOW", "2026-12-06T09:00:00+03:00")
    assert confirm(client, "B-MILK-EXPIRING", 1).json()["error"] == "batch_expired"


def test_roles_are_checked_on_server(client, handover):
    assert client.get("/fund/budget").status_code == 401
    assert client.get("/fund/budget", headers={"X-Demo-Token": "nope"}).status_code == 401
    for headers in (STORE, family(1)):
        assert client.post("/fund/plans", json={"handover_at": handover}, headers=headers).status_code == 403
        assert client.post("/fund/plans/1/approve", headers=headers).status_code == 403
        assert client.put("/fund/budget", json={"total_kopecks": 1}, headers=headers).status_code == 403
    for headers in (FUND, family(1)):
        assert confirm(client, "B-MILK", 1, headers).status_code == 403
    assert client.get("/household/set", headers=FUND).status_code == 403
    assert confirm(client, "B-MILK", 1, OTHER_STORE).status_code == 404
    assert client.post("/store/batches/B-MILK/withdraw", headers=OTHER_STORE).status_code == 404
    own = client.get("/store/batches", headers=OTHER_STORE).json()
    assert [b["id"] for b in own] == ["B-OTHER-BUCKWHEAT"]


def test_money_must_be_integer_kopecks(client):
    assert set_budget(client, 100.5).status_code == 422
    assert set_budget(client, -1).status_code == 422


def test_naive_handover_is_rejected(client):
    r = client.post("/fund/plans", json={"handover_at": "2026-12-06T09:00:00"}, headers=FUND)
    assert r.status_code == 422


def test_plan_list_and_reference_are_fund_only(client, handover):
    first, second = make_plan(client, handover), make_plan(client, handover)
    assert [p["id"] for p in client.get("/fund/plans", headers=FUND).json()] == [second["id"], first["id"]]
    assert client.get("/fund/reference", headers=FUND).json()["households"]["hh-1"] == "Демо-семья 1"
    for headers in (STORE, family(1)):
        assert client.get("/fund/plans", headers=headers).status_code == 403
        assert client.get("/fund/reference", headers=headers).status_code == 403
