"""Сквозной путь по HTTP против запущенного API. Нужна свежая демобаза.

uv run python scripts/smoke.py            # пройти сценарий и сохранить снимок
uv run python scripts/smoke.py --verify   # после перезапуска сравнить состояние
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
SNAPSHOT = Path(__file__).resolve().parent.parent / ".smoke_state.json"
CONFIRM = {"B-MILK": 5, "B-MILK-EXPIRING": 12, "B-BREAD": 4, "B-BREAD-UNKNOWN": 8, "B-CHICKEN": 3}


def call(token, method, path, body=None):
    request = urllib.request.Request(
        BASE + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"X-Demo-Token": token, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def ok(token, method, path, body=None):
    status, data = call(token, method, path, body)
    assert status < 300, (path, status, data)
    return data


def state():
    return {
        "budget": ok("demo-fund", "GET", "/fund/budget"),
        "batches": ok("demo-store-1", "GET", "/store/batches"),
        "families": [ok(f"demo-hh-{n}", "GET", "/household/set") for n in range(1, 5)],
    }


def main():
    if "--verify" in sys.argv:
        assert state() == json.loads(SNAPSHOT.read_text()), "состояние изменилось"
        print("OK: состояние сохранилось")
        return
    for batch_id, packs in CONFIRM.items():
        ok("demo-store-1", "POST", f"/store/batches/{batch_id}/confirm", {"packs": packs, "condition_checked": True})
    print("1. магазин подтвердил партии:", CONFIRM)
    plan = ok("demo-fund", "POST", "/fund/plans", {"handover_at": "2026-12-06T09:00:00+03:00"})
    approved = ok("demo-fund", "POST", f"/fund/plans/{plan['id']}/approve")
    assert not approved["already_approved"]
    before = state()
    again = ok("demo-fund", "POST", f"/fund/plans/{plan['id']}/approve")
    assert again["already_approved"] and state() == before
    print(f"2. план {plan['id']} утверждён, закупки {plan['purchase_total_kopecks']} коп., "
          f"бюджет {approved['budget']}; повтор ничего не списал")
    for family in before["families"]:
        items = [(i["sku_id"], i["source"], i["packs"]) for i in family["items"]]
        unmet = [(n["category"], n["missing_packs"], n["reason"]) for n in family["needs"] if n["missing_packs"]]
        print(f"3. {family['household_id']}: набор {items}\n   не закрыто {unmet}")
    for excluded in plan["exclusions"]:
        if excluded["household_id"] is None:
            print("   исключена партия", excluded["batch_id"], excluded["reasons"])
    SNAPSHOT.write_text(json.dumps(before, ensure_ascii=False))
    print("OK")


if __name__ == "__main__":
    main()
