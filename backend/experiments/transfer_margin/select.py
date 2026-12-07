"""Выбор проверочных пар до чтения продаж: читаются только store_id и product_id train.

    uv run python -I experiments/transfer_margin/select.py

Пары ранжируются тем же хешем, что исходная выборка; исходные — ранги 1–1000, проверочные — 1001–2000.
Список и его sha256 записываются один раз и повторно не перезаписываются.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import csv
import json
from datetime import datetime

from experiments.freshretail import data
from experiments.freshretail.fetch import sha256
from experiments.run import write_csv, write_json

HERE = Path(__file__).resolve().parent
SEED = 20261204
ORIGINAL = 1000


def original_pairs(path: Path) -> list[tuple[int, int]]:
    with path.open(encoding="utf-8", newline="") as f:
        return [(int(r["store_id"]), int(r["product_id"])) for r in csv.DictReader(f)]


def check_pairs(pairs: list[tuple[int, int]], original: list[tuple[int, int]], count: int) -> list[tuple[int, int, str]]:
    """Ранги ORIGINAL+1 … ORIGINAL+count. Первые ORIGINAL рангов обязаны совпасть с исходной выборкой."""
    ranked = data.sample_pairs(pairs, ORIGINAL + count, SEED)
    if [(s, p) for s, p, _ in ranked[:ORIGINAL]] != original:
        raise SystemExit("первые 1000 рангов не совпали с исходной выборкой: правило хеша другое")
    chosen = ranked[ORIGINAL:]
    if {(s, p) for s, p, _ in chosen} & set(original) or len(chosen) != count:
        raise SystemExit("проверочные пары пересекаются с исходными")
    return chosen


def main() -> None:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    spec = config["check_pairs"]
    target, lock = ROOT / spec["file"], ROOT / spec["lock"]
    if target.exists() or lock.exists():
        raise SystemExit("список проверочных пар уже сохранён")
    parquet = ROOT / "data" / "freshretailnet" / config["dataset"]["revision"] / "train.parquet"
    if sha256(parquet) != config["dataset"]["train_sha256"]:
        raise SystemExit("train.parquet отличается от зафиксированной ревизии")
    reference = ROOT / spec["disjoint_from"]
    chosen = check_pairs(data.all_pairs(parquet), original_pairs(reference), spec["count"])
    write_csv(target, [dict(rank=ORIGINAL + i + 1, store_id=s, product_id=p, sha256=h)
                       for i, (s, p, h) in enumerate(chosen)])
    write_json(lock, {
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "file": spec["file"], "sha256": sha256(target), "count": len(chosen),
        "columns_read": ["store_id", "product_id"], "original_pairs_sha256": sha256(reference),
    })
    print(f"сохранено {len(chosen)} пар: {target}")


if __name__ == "__main__":
    main()
