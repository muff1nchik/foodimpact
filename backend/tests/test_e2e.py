"""Сквозной путь: магазин → фонд → семья через API и одну базу."""

from collections import Counter

from conftest import CONFIRMED, FUND, STORE, approve, confirm_demo, family, make_plan


def batches(client):
    return {b["id"]: b for b in client.get("/store/batches", headers=STORE).json()}


def test_end_to_end(client, handover):
    before = batches(client)
    assert all(b["status"] == "unconfirmed" and b["available_packs"] == 0 for b in before.values())
    assert before["B-BREAD"]["potential_surplus_packs"] > 0

    # Прогнозный излишек сам по себе наличия не создаёт.
    assert all(line["source"] == "purchase" for line in make_plan(client, handover)["lines"])

    confirm_demo(client)
    plan = make_plan(client, handover)
    assert plan["status"] == "draft"
    # Черновик ничего не списывает и семье не виден.
    assert client.get("/fund/budget", headers=FUND).json()["spent_kopecks"] == 0
    assert batches(client)["B-MILK"]["available_packs"] == 5
    assert client.get("/household/set", headers=family(1)).json()["items"] == []

    from_batches = [l for l in plan["lines"] if l["source"] == "batch"]
    used = Counter()
    for line in from_batches:
        used[line["batch_id"]] += line["packs"]
    assert used and set(used) <= {"B-MILK", "B-BREAD", "B-CHICKEN"}
    assert all(used[b] <= CONFIRMED[b] for b in used)

    total = sum(l["packs"] * l["unit_price_kopecks"] for l in plan["lines"] if l["source"] == "purchase")
    assert 0 < total == plan["purchase_total_kopecks"] <= 90_000

    result = approve(client, plan["id"]).json()
    assert result["already_approved"] is False
    assert result["plan"]["status"] == "approved"
    assert result["budget"] == {
        "total_kopecks": 90_000,
        "spent_kopecks": total,
        "remaining_kopecks": 90_000 - total,
    }
    after = batches(client)
    for batch_id, packs in used.items():
        assert after[batch_id]["available_packs"] == CONFIRMED[batch_id] - packs
        assert after[batch_id]["on_hand_packs"] == before[batch_id]["on_hand_packs"] - packs

    sets = {n: client.get("/household/set", headers=family(n)).json() for n in range(1, 5)}
    delivered = Counter()
    for n, data in sets.items():
        assert data["household_id"] == f"hh-{n}"
        for item in data["items"]:
            delivered[(f"hh-{n}", item["source"], item["batch_id"], item["sku_id"])] += item["packs"]
        for need in data["needs"]:
            got = sum(i["packs"] for i in data["items"] if i["category"] == need["category"])
            assert got == need["covered_packs"]
            assert need["covered_packs"] + need["missing_packs"] == need["required_packs"]
            assert (need["reason"] is None) == (need["missing_packs"] == 0)
    assert delivered == Counter(
        {(l["household_id"], l["source"], l["batch_id"], l["sku_id"]): l["packs"] for l in plan["lines"]}
    )
    assert any(i["source"] == "batch" for d in sets.values() for i in d["items"])
    # Бюджета на всё не хватает: дефицит виден и объяснён.
    unmet = [need for d in sets.values() for need in d["needs"] if need["missing_packs"]]
    assert unmet and "budget_insufficient" in {need["reason"] for need in unmet}


def test_seed_and_plan_are_reproducible(client, handover):
    from app.db import new_session
    from app.models import Base, Sale
    from app.seed import seed
    from sqlalchemy import select, text

    def snapshot():
        with new_session() as s:
            sales = [(r.store_id, r.sku_id, r.day, r.packs) for r in s.scalars(select(Sale).order_by(Sale.store_id, Sale.sku_id, Sale.day))]
        confirm_demo(client)
        plan = make_plan(client, handover)
        return sales, {k: plan[k] for k in ("lines", "deficits", "exclusions", "purchase_total_kopecks")}

    first = snapshot()
    with new_session() as s:
        s.execute(text(f"TRUNCATE {', '.join(t.name for t in Base.metadata.sorted_tables)} RESTART IDENTITY CASCADE"))
        s.commit()
        seed(s)
    assert snapshot() == first
