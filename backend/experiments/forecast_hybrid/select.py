"""Выбор отложенных пар до чтения продаж: читаются только store_id и product_id train.

    uv run python -I experiments/forecast_hybrid/select.py

Пары ранжируются тем же хешем, что прежние выборки: ранги 1–1000 — исходные пары,
1001–2000 — проверочные эксперимента со страховым запасом, 2001–3000 — отложенные пары этого
эксперимента. Список и его sha256 записываются один раз и повторно не перезаписываются.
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


def read_pairs(path: Path) -> list[tuple[int, int]]:
    with path.open(encoding="utf-8", newline="") as f:
        return [(int(r["store_id"]), int(r["product_id"])) for r in csv.DictReader(f)]


def heldout(pairs: list[tuple[int, int]], earlier: list[list[tuple[int, int]]], first_rank: int, count: int):
    """Ранги first_rank … first_rank+count-1. Более ранние ранги обязаны совпасть с прежними выборками по порядку."""
    ranked = data.sample_pairs(pairs, first_rank - 1 + count, SEED)
    expected = [p for block in earlier for p in block]
    if [(s, p) for s, p, _ in ranked[: first_rank - 1]] != expected:
        raise SystemExit("ранние ранги не совпали с прежними выборками: правило хеша другое")
    chosen = ranked[first_rank - 1:]
    if {(s, p) for s, p, _ in chosen} & set(expected) or len(chosen) != count:
        raise SystemExit("отложенные пары пересекаются с прежними выборками")
    return chosen


def main() -> None:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    spec = config["heldout_pairs"]
    target, lock = ROOT / spec["file"], ROOT / spec["lock"]
    if target.exists() or lock.exists():
        raise SystemExit("список отложенных пар уже сохранён")
    parquet = ROOT / "data" / "freshretailnet" / config["dataset"]["revision"] / "train.parquet"
    if sha256(parquet) != config["dataset"]["train_sha256"]:
        raise SystemExit("train.parquet отличается от зафиксированной ревизии")
    earlier = [read_pairs(ROOT / f) for f in spec["disjoint_from"]]
    chosen = heldout(data.all_pairs(parquet), earlier, spec["first_rank"], spec["count"])
    write_csv(target, [dict(rank=spec["first_rank"] + i, store_id=s, product_id=p, sha256=h)
                       for i, (s, p, h) in enumerate(chosen)])
    write_json(lock, {
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "file": spec["file"], "sha256": sha256(target), "count": len(chosen),
        "columns_read": ["store_id", "product_id"],
        "config_sha256": sha256(HERE / "config.json"),
        "disjoint_from_sha256": {f: sha256(ROOT / f) for f in spec["disjoint_from"]},
    })
    print(f"сохранено {len(chosen)} пар: {target}")


if __name__ == "__main__":
    main()
