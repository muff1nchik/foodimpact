"""Выбор отложенных пар до чтения продаж: читаются только store_id и product_id train.

    uv run python -I experiments/availability/select.py

Ранги 1–1000, 1001–2000 и 2001–3000 обязаны совпасть с прежними выборками; отложенные — 3001–4000.
Список и его sha256 записываются один раз и повторно не перезаписываются.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
from datetime import datetime

from experiments.forecast_hybrid.select import heldout, read_pairs
from experiments.freshretail import data
from experiments.freshretail.fetch import sha256
from experiments.run import write_csv, write_json

HERE = Path(__file__).resolve().parent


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
