"""Городской план: несколько магазинов, пункты выдачи и сводка «Куда пойдёт помощь»."""

import os
from collections import Counter, defaultdict
from datetime import timedelta

from alembic import command
from alembic.config import Config
from conftest import FUND, OTHER_STORE, STORE, approve, confirm, confirm_demo, family, make_plan
from sqlalchemy import text

from app import config
from app.db import new_session
from app.models import Batch, DemoUser, Household, Sale, Store

STORE_3 = {"X-Demo-Token": "demo-store-3"}


def reference(client):
    return client.get("/fund/reference", headers=FUND).json()


def check_distribution(client, plan):
    """Сводка выводится из строк и дефицитов того же плана; каждая упаковка и семья — ровно один раз."""
    ref = reference(client)
    point_of, store_of = ref["household_points"], ref["batch_stores"]
    d = plan["distribution"]
    assert (d["plan_id"], d["status"]) == (plan["id"], plan["status"])

    store, bought, helped = Counter(), Counter(), defaultdict(set)
    sources, missing = defaultdict(Counter), defaultdict(Counter)
    for line in plan["lines"]:
        p = point_of[line["household_id"]]
        helped[p].add(line["household_id"])
        if line["source"] == "batch":
            store[p] += line["packs"]
            sources[p][store_of[line["batch_id"]]] += line["packs"]
        else:
            bought[p] += line["packs"]
    for item in plan["deficits"]:
        missing[point_of[item["household_id"]]][item["category"]] += item["missing_packs"]

    groups = {g["pickup_point_id"]: g for g in d["points"]}
    assert len(groups) == len(d["points"])
    assert set(ref["pickup_points"]) <= set(groups)
    for p, g in groups.items():
        assert g["name"] == ref["pickup_points"].get(p)
        assert g["store_packs"] == store[p] == sum(s["packs"] for s in g["sources"])
        assert g["purchase_packs"] == bought[p]
        assert g["households_helped"] == len(helped[p])
        assert g["households_total"] == sum(1 for h in point_of.values() if h == p)
        assert {s["store_id"]: s["packs"] for s in g["sources"]} == dict(sources[p])
        assert all(s["store_name"] == ref["stores"][s["store_id"]] for s in g["sources"])
        assert {x["category"]: x["missing_packs"] for x in g["deficits"]} == dict(missing[p])
        assert g["missing_packs"] == sum(missing[p].values())
    # Итоги по пунктам сходятся со строками плана, семья считается в одном пункте.
    assert sum(g["store_packs"] + g["purchase_packs"] for g in groups.values()) == sum(
        l["packs"] for l in plan["lines"]
    )
    assert sum(g["households_helped"] for g in groups.values()) == len(
        {l["household_id"] for l in plan["lines"]}
    ) == d["totals"]["households_helped"]
    assert d["totals"]["store_packs"] == sum(g["store_packs"] for g in groups.values())
    assert d["totals"]["purchase_packs"] == sum(g["purchase_packs"] for g in groups.values())
    assert d["totals"]["missing_packs"] == sum(x["missing_packs"] for x in plan["deficits"])
    return groups


def test_demo_accounts_come_from_data(client):
    accounts = client.get("/demo/accounts").json()
    assert [s["id"] for s in accounts["stores"]] == ["store-1", "store-2"]
    assert accounts["stores"][0] == {"id": "store-1", "name": "Демо-магазин 1", "token": "demo-store-1"}
    assert [h["id"] for h in accounts["households"]] == ["hh-1", "hh-2", "hh-3", "hh-4"]


def test_two_stores_plan_by_pickup_point(client, handover):
    confirm_demo(client)
    assert confirm(client, "B-OTHER-BUCKWHEAT", 20, OTHER_STORE).status_code == 200

    plan = make_plan(client, handover)
    groups = check_distribution(client, plan)
    assert plan["distribution"]["status"] == "draft"
    assert [g["pickup_point_id"] for g in plan["distribution"]["points"]] == ["pp-1", "pp-2"]
    # Оба магазина реально дают упаковки в план.
    used = {s["store_id"] for g in groups.values() for s in g["sources"]}
    assert used == {"store-1", "store-2"}
    assert groups["pp-1"]["households_helped"] == 2 and groups["pp-2"]["households_helped"] == 2
    # Черновик ничего не списывает.
    assert client.get("/fund/budget", headers=FUND).json()["spent_kopecks"] == 0

    result = approve(client, plan["id"]).json()
    approved = result["plan"]
    assert approved["distribution"]["status"] == "approved"
    # Сводка утверждённого плана совпадает с черновиком: строки те же.
    assert approved["distribution"]["points"] == plan["distribution"]["points"]
    assert result["budget"]["spent_kopecks"] == plan["purchase_total_kopecks"]
    again = client.get(f"/fund/plans/{plan['id']}", headers=FUND).json()
    assert again["distribution"] == approved["distribution"]
    check_distribution(client, again)

    for n, point in [(1, "pp-1"), (2, "pp-1"), (3, "pp-2"), (4, "pp-2")]:
        data = client.get("/household/set", headers=family(n)).json()
        assert data["pickup_point"]["id"] == point
        assert data["items"] == [] or all(i["plan_id"] == plan["id"] for i in data["items"])
    grain = [i for i in client.get("/household/set", headers=family(1)).json()["items"] if i["category"] == "grain"]
    assert grain and all(i["batch_id"] == "B-OTHER-BUCKWHEAT" for i in grain)


def add_third_store():
    """Третий магазин только в тестовой базе: партия фасоли, которую можно выдать семье без холодильника."""
    now = config.now()
    with new_session() as s:
        s.add(Store(id="store-3", name="Демо-магазин 3"))
        s.flush()
        s.add(DemoUser(token="demo-store-3", role="store", store_id="store-3"))
        s.add(
            Batch(
                id="B-S3-BEANS", store_id="store-3", sku_id="beans", on_hand_packs=10,
                expires_at=now + timedelta(days=30), allergens=[],
            )
        )
        s.add_all(
            Sale(store_id="store-3", sku_id="beans", day=now.date() - timedelta(days=d), packs=1)
            for d in range(1, 8)
        )
        s.commit()


def test_three_stores_two_points(client, handover):
    add_third_store()
    assert [s["id"] for s in client.get("/demo/accounts").json()["stores"]] == ["store-1", "store-2", "store-3"]
    assert [b["id"] for b in client.get("/store/batches", headers=STORE_3).json()] == ["B-S3-BEANS"]

    # Чужую партию подтвердить нельзя ни в одну сторону, и она не меняется.
    for headers, batch_id in [(STORE, "B-S3-BEANS"), (OTHER_STORE, "B-S3-BEANS"), (STORE_3, "B-MILK")]:
        r = confirm(client, batch_id, 1, headers)
        assert (r.status_code, r.json()["error"]) == (404, "batch_not_found")
        r = client.post(f"/store/batches/{batch_id}/withdraw", headers=headers)
        assert r.status_code == 404
    with new_session() as s:
        assert (s.get(Batch, "B-S3-BEANS").status, s.get(Batch, "B-S3-BEANS").available_packs) == ("unconfirmed", 0)
        assert s.get(Batch, "B-MILK").status == "unconfirmed"

    confirm_demo(client)
    assert confirm(client, "B-OTHER-BUCKWHEAT", 20, OTHER_STORE).status_code == 200
    assert confirm(client, "B-S3-BEANS", 10, STORE_3).status_code == 200
    plan = make_plan(client, handover)
    groups = check_distribution(client, plan)
    beans = [l for l in plan["lines"] if l["batch_id"] == "B-S3-BEANS"]
    assert beans, "партия третьего магазина должна попасть в расчёт"
    assert {s["store_id"] for g in groups.values() for s in g["sources"]} == {"store-1", "store-2", "store-3"}
    # Семья 3 без холодильника получает фасоль третьего магазина в пункте Б.
    assert any(l["household_id"] == "hh-3" for l in beans)
    assert any(s["store_id"] == "store-3" for s in groups["pp-2"]["sources"])

    assert approve(client, plan["id"]).status_code == 200
    taken = sum(l["packs"] for l in beans)
    after = {b["id"]: b for b in client.get("/store/batches", headers=STORE_3).json()}["B-S3-BEANS"]
    assert (after["on_hand_packs"], after["available_packs"]) == (10 - taken, 10 - taken)
    items = client.get("/household/set", headers=family(3)).json()["items"]
    assert any(i["batch_id"] == "B-S3-BEANS" for i in items)


def test_household_without_point_is_grouped_and_keeps_its_set(client, handover):
    with new_session() as s:
        s.get(Household, "hh-4").pickup_point_id = None
        s.commit()
    confirm_demo(client)
    plan = make_plan(client, handover)
    groups = check_distribution(client, plan)
    assert [g["pickup_point_id"] for g in plan["distribution"]["points"]] == ["pp-1", "pp-2", None]
    assert groups[None]["name"] is None and groups[None]["households_total"] == 1
    assert groups["pp-2"]["households_total"] == 1
    approve(client, plan["id"])
    data = client.get("/household/set", headers=family(4)).json()
    assert data["pickup_point"] is None
    assert data["items"] and all(i["plan_id"] == plan["id"] for i in data["items"])


def test_no_unassigned_group_when_everyone_has_a_point(client, handover):
    plan = make_plan(client, handover)
    assert None not in {g["pickup_point_id"] for g in plan["distribution"]["points"]}
    check_distribution(client, plan)


def test_migration_keeps_records_and_approved_plans(client, handover):
    """Состояние базы 0001 с утверждённым планом → upgrade head: записи и план целы, пунктов у семей нет."""
    confirm_demo(client)
    plan = make_plan(client, handover)
    approve(client, plan["id"])
    cfg = Config(os.path.join(os.path.dirname(__file__), "..", "alembic.ini"))

    def snapshot():
        with new_session() as s:
            return {
                t: s.execute(text(f"SELECT * FROM {t} ORDER BY 1")).all()
                for t in ("stores", "batches", "plan_lines", "budget", "needs", "demo_users")
            } | {
                "households": s.execute(text("SELECT id, label, allergies::text FROM households ORDER BY 1")).all(),
                # Столбцы 0001; столбцы связи пересчёта (0003) после upgrade пустые.
                "plans": s.execute(text(
                    "SELECT id, status, handover_at, created_at, approved_at, purchase_total_kopecks, "
                    "exclusions::text, deficits::text FROM plans ORDER BY 1")).all(),
            }

    command.downgrade(cfg, "0001")
    before = snapshot()
    command.upgrade(cfg, "head")
    assert snapshot() == before
    with new_session() as s:
        assert s.execute(text("SELECT count(*) FROM households WHERE pickup_point_id IS NOT NULL")).scalar() == 0
        assert s.execute(text("SELECT count(*) FROM pickup_points")).scalar() == 0
        assert s.execute(text("SELECT count(*) FROM plans WHERE replaces_plan_id IS NOT NULL OR replace_reasons IS NOT NULL")).scalar() == 0

    stored = client.get(f"/fund/plans/{plan['id']}", headers=FUND).json()
    assert stored["status"] == "approved" and stored["lines"] == plan["lines"]
    groups = check_distribution(client, stored)
    assert list(groups) == [None] and groups[None]["households_total"] == 4
    data = client.get("/household/set", headers=family(1)).json()
    assert data["pickup_point"] is None and data["items"]


# ---------- до и после пересчёта ----------

def figures(client, plan):
    """Показатели по пунктам заново из строк и дефицитов плана (независимо от сервера)."""
    ref = reference(client)
    out = defaultdict(lambda: dict(store_packs=0, purchase_packs=0, purchase_kopecks=0, deficits=Counter()))
    for p in ref["pickup_points"]:
        out[p]
    for line in plan["lines"]:
        f = out[ref["household_points"][line["household_id"]]]
        if line["source"] == "batch":
            f["store_packs"] += line["packs"]
        else:
            f["purchase_packs"] += line["packs"]
            f["purchase_kopecks"] += line["packs"] * line["unit_price_kopecks"]
    for d in plan["deficits"]:
        out[ref["household_points"][d["household_id"]]]["deficits"][d["category"]] += d["missing_packs"]
    return out


def check_comparison(client, old, new):
    c = new["comparison"]
    assert (c["previous_plan_id"], c["plan_id"]) == (old["id"], new["id"])
    before, after = figures(client, old), figures(client, new)
    assert {r["pickup_point_id"] for r in c["points"]} == set(before) | set(after)
    for row in c["points"]:
        p = row["pickup_point_id"]
        for side, expected in (("before", before[p]), ("after", after[p])):
            assert row[side] == dict(store_packs=expected["store_packs"], purchase_packs=expected["purchase_packs"],
                                     purchase_kopecks=expected["purchase_kopecks"],
                                     missing_packs=sum(expected["deficits"].values()))
        cats = set(before[p]["deficits"]) | set(after[p]["deficits"])
        assert row["deficits"] == [dict(category=k, before=before[p]["deficits"][k], after=after[p]["deficits"][k])
                                   for k in sorted(cats)]
    for side, plan in (("before", old), ("after", new)):
        t = c["totals"][side]
        assert t["store_packs"] == sum(l["packs"] for l in plan["lines"] if l["source"] == "batch")
        assert t["purchase_kopecks"] == plan["purchase_total_kopecks"]
        assert t["missing_packs"] == sum(d["missing_packs"] for d in plan["deficits"])
    return c


def recall_setup(client, handover):
    for batch, packs in (("B-MILK", 5), ("B-BREAD", 4), ("B-CHICKEN", 3)):
        assert confirm(client, batch, packs).status_code == 200
    assert confirm(client, "B-OTHER-BUCKWHEAT", 8, OTHER_STORE).status_code == 200
    old = make_plan(client, handover)
    assert client.post("/store/batches/B-MILK/withdraw", headers=STORE).status_code == 200
    return old


def test_recalculation_after_recall_compares_both_plans(client, handover):
    old = recall_setup(client, handover)
    assert approve(client, old["id"]).status_code == 409
    new = make_plan(client, handover)
    assert new["replaces_plan_id"] == old["id"] and not new["stale"]
    c = check_comparison(client, old, new)

    assert (c["totals"]["before"]["store_packs"], c["totals"]["after"]["store_packs"]) == (18, 14)
    assert (c["totals"]["before"]["purchase_kopecks"], c["totals"]["after"]["purchase_kopecks"]) == (86_000, 89_000)
    points = {r["pickup_point_id"]: r for r in c["points"]}
    assert (points["pp-1"]["before"]["missing_packs"], points["pp-1"]["after"]["missing_packs"]) == (1, 4)
    assert (points["pp-2"]["before"]["missing_packs"], points["pp-2"]["after"]["missing_packs"]) == (3, 3)
    assert None not in points  # у всех семей есть пункт — группы «не назначен» нет

    # Причина: отзыв молока магазином 1, записанный в момент пересчёта.
    assert c["previous_stale"] and c["reasons"]
    assert {r["batch_id"] for r in c["reasons"]} == {"B-MILK"}
    assert "not_confirmed" in {r["code"] for r in c["reasons"]}
    assert all(r["store_id"] == "store-1" and r["store_name"] == "Демо-магазин 1" for r in c["reasons"])
    # Замена: у задетых семей молоко магазина ушло, пришло то, чего в старом плане не было.
    milk = {l["household_id"]: l["packs"] for l in old["lines"] if l["batch_id"] == "B-MILK"}
    direct = [r for r in c["replacements"] if r["direct"]]
    assert {(r["household_id"], r["category"]) for r in direct} == {(h, "dairy") for h in milk}
    for r in direct:
        assert {(x["batch_id"], x["packs"]) for x in r["removed"] if x["batch_id"]} == {("B-MILK", milk[r["household_id"]])}
        assert all(x["batch_id"] != "B-MILK" for x in r["added"])
    # Косвенно: семья 2 лишилась одной закупки овсяного напитка (бюджет ушёл на молоко семье 1).
    indirect = [r for r in c["replacements"] if not r["direct"]]
    assert [(r["household_id"], r["category"], r["missing_before"], r["missing_after"]) for r in indirect] == [("hh-2", "dairy", 0, 1)]
    assert [(x["source"], x["sku_id"], x["packs"]) for x in indirect[0]["removed"]] == [("purchase", "oat-drink", 1)]
    # Изменения семей сходятся с разницей пунктов: дефицит и закупки в рублях.
    for row in c["points"]:
        mine = [r for r in c["replacements"] if r["pickup_point_id"] == row["pickup_point_id"]]
        assert sum(r["missing_after"] - r["missing_before"] for r in mine) == row["after"]["missing_packs"] - row["before"]["missing_packs"]
        assert sum(x["kopecks"] for r in mine for x in r["added"]) - sum(x["kopecks"] for r in mine for x in r["removed"]) == \
            row["after"]["purchase_kopecks"] - row["before"]["purchase_kopecks"]
        assert sum(x["packs"] for r in mine for x in r["added"] if x["source"] == "batch") - \
            sum(x["packs"] for r in mine for x in r["removed"] if x["source"] == "batch") == \
            row["after"]["store_packs"] - row["before"]["store_packs"]
    hh1 = next(r for r in c["replacements"] if r["household_id"] == "hh-1")
    assert [(x["source"], x["sku_id"], x["packs"]) for x in hh1["added"]] == [("purchase", "milk", 2)]
    assert hh1["added"][0]["kopecks"] == 2 * next(l["unit_price_kopecks"] for l in new["lines"]
                                                   if (l["household_id"], l["sku_id"], l["source"]) == ("hh-1", "milk", "purchase"))

    # Старый черновик помечен устаревшим и после утверждения нового; утвердить его нельзя.
    listed = {p["id"]: p for p in client.get("/fund/plans", headers=FUND).json()}
    assert listed[old["id"]]["stale"] and listed[old["id"]]["replaced_by_plan_id"] == new["id"]
    assert approve(client, new["id"]).status_code == 200
    listed = {p["id"]: p for p in client.get("/fund/plans", headers=FUND).json()}
    assert listed[old["id"]]["stale"] and listed[old["id"]]["status"] == "draft"
    assert listed[new["id"]]["comparison"] == {**c}  # причина записана при пересчёте и не меняется
    assert approve(client, old["id"]).status_code == 409
    items = client.get("/household/set", headers=family(1)).json()["items"]
    assert {i["plan_id"] for i in items} == {new["id"]}


def test_recalculation_without_changes_is_not_stale(client, handover):
    confirm_demo(client)
    old = make_plan(client, handover)
    new = make_plan(client, handover)
    c = check_comparison(client, old, new)
    assert not c["previous_stale"] and c["reasons"] == [] and c["replacements"] == []
    assert all(r["before"] == r["after"] for r in c["points"])
    listed = {p["id"]: p for p in client.get("/fund/plans", headers=FUND).json()}
    assert not listed[old["id"]]["stale"] and listed[old["id"]]["replaced_by_plan_id"] == new["id"]


def test_plan_after_approved_one_replaces_nothing(client, handover):
    confirm_demo(client)
    first = make_plan(client, handover)
    assert approve(client, first["id"]).status_code == 200
    second = make_plan(client, handover)
    assert second["replaces_plan_id"] is None and second["comparison"] is None


def ledger(client):
    """Бюджет, остатки и статусы всех партий обоих магазинов, статусы всех планов."""
    stock = {b["id"]: (b["status"], b["on_hand_packs"], b["available_packs"])
             for who in (STORE, OTHER_STORE) for b in client.get("/store/batches", headers=who).json()}
    plans = {p["id"]: p["status"] for p in client.get("/fund/plans", headers=FUND).json()}
    return client.get("/fund/budget", headers=FUND).json(), stock, plans


def test_superseded_stale_draft_cannot_be_approved_after_batch_reconfirmed(client, handover):
    """Регрессия: №1 заменён пересчётом из-за отзыва молока, магазин вернул молоко — №1 всё равно не утверждается."""
    assert confirm(client, "B-MILK", 5).status_code == 200
    first = make_plan(client, handover)
    assert any(l["batch_id"] == "B-MILK" for l in first["lines"])
    assert client.post("/store/batches/B-MILK/withdraw", headers=STORE).status_code == 200
    second = make_plan(client, handover)
    assert second["replaces_plan_id"] == first["id"]
    assert {r["batch_id"] for r in second["comparison"]["reasons"]} == {"B-MILK"}
    # Магазин снова подтверждает молоко в исходном количестве; №2 ещё не утверждён.
    assert confirm(client, "B-MILK", 5).status_code == 200

    before = ledger(client)
    response = approve(client, first["id"])
    assert response.status_code == 409, response.text
    body = response.json()
    assert body["error"] == "plan_stale"
    assert body["details"][0] == {"code": "replaced_by_recalculation", "replaced_by_plan_id": second["id"]}
    assert ledger(client) == before
    assert before[2] == {first["id"]: "draft", second["id"]: "draft"}

    ok = approve(client, second["id"])
    assert ok.status_code == 200 and ok.json()["already_approved"] is False
    after = ledger(client)
    for _ in range(2):  # семья обновляет страницу
        items = client.get("/household/set", headers=family(1)).json()["items"]
        assert items and {i["plan_id"] for i in items} == {second["id"]}
    again = approve(client, second["id"])
    assert again.status_code == 200 and again.json()["already_approved"] is True
    assert approve(client, first["id"]).status_code == 409
    assert ledger(client) == after
    assert after[2] == {first["id"]: "draft", second["id"]: "approved"}


def test_draft_replaced_without_reasons_keeps_previous_behaviour(client, handover):
    """Обычный пересчёт выполнимого черновика: причин нет, утверждение идёт прежними проверками."""
    confirm_demo(client)
    first = make_plan(client, handover)
    second = make_plan(client, handover)
    assert second["replaces_plan_id"] == first["id"] and second["comparison"]["reasons"] == []
    assert approve(client, first["id"]).status_code == 200
    assert approve(client, first["id"]).json()["already_approved"] is True
    # Второй черновик теперь закрыл бы те же потребности повторно — прежняя проверка его останавливает.
    assert approve(client, second["id"]).status_code == 409
