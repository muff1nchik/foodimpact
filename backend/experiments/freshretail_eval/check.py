"""Покрытие eval до расчёта метрик: читаются только идентификаторы пар и даты.

    uv run python -I experiments/freshretail_eval/check.py

Код выхода не ноль, если даты пересекаются с train, календарь разорван или не хватает пар.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
from datetime import date, timedelta

import pyarrow.parquet as pq

from experiments.freshretail.fetch import data_path
from experiments.freshretail_eval.fetch import eval_path
from experiments.freshretail_test import run as pt

HERE = Path(__file__).resolve().parent
KEYS = ["store_id", "product_id", "dt"]


def keys(path: Path):
    return pq.read_table(path, columns=KEYS).to_pandas()


def coverage(train_path: Path, eval_path_: Path, pairs: list[tuple[int, int]], config: dict) -> dict:
    period = pt.periods(config)
    history_days = pt.days(config["calendar"]["history_from"], config["calendar"]["train_targets"][1])
    test_days = period["test_targets"]
    report, problems = {"columns_read": KEYS}, []
    frames = {"train": keys(train_path), "eval": keys(eval_path_)}
    dates, per_pair = {}, {}
    for name, frame in frames.items():
        nulls = int(frame.isna().sum().sum())
        frame = frame.dropna()
        found = sorted(date.fromisoformat(d) for d in frame.dt.unique())
        grouped = frame.groupby(["store_id", "product_id"]).dt
        per_pair[name] = {(int(s), int(p)): n for (s, p), n in grouped.nunique().items()}
        dates[name] = found
        report[name] = {
            "rows": len(frame), "pairs": len(per_pair[name]), "first_date": found[0].isoformat(),
            "last_date": found[-1].isoformat(), "unique_dates": len(found),
            "calendar_gaps": sum((b - a).days != 1 for a, b in zip(found, found[1:])),
            "duplicate_pair_dates": int(frame.duplicated(KEYS).sum()), "null_keys": nulls,
            "pairs_without_all_dates": sum(n != len(found) for n in per_pair[name].values()),
        }
        if nulls:
            problems.append(f"{name}: пустые ключи или даты: {nulls}")
        if report[name]["duplicate_pair_dates"]:
            problems.append(f"{name}: повторы пара × дата: {report[name]['duplicate_pair_dates']}")
        if report[name]["calendar_gaps"]:
            problems.append(f"{name}: пропуски в календаре: {report[name]['calendar_gaps']}")

    overlap = sorted(set(dates["train"]) & set(dates["eval"]))
    report["overlap_dates"] = [d.isoformat() for d in overlap]
    report["days_from_train_end_to_eval_start"] = (dates["eval"][0] - dates["train"][-1]).days
    if overlap:
        problems.append(f"даты eval пересекаются с train: {len(overlap)}")
    if report["days_from_train_end_to_eval_start"] != 1:
        problems.append("eval не начинается на следующий день после train")
    if dates["train"] != history_days:
        problems.append(f"даты train отличаются от {history_days[0]} … {history_days[-1]}")
    if dates["eval"] != test_days:
        problems.append(f"даты eval отличаются от {test_days[0]} … {test_days[-1]}")

    report["train_pairs_missing_in_eval"] = len(set(per_pair["train"]) - set(per_pair["eval"]))
    report["eval_pairs_missing_in_train"] = len(set(per_pair["eval"]) - set(per_pair["train"]))
    chosen = {}
    for name, needed, title in (("eval", len(test_days), "в eval"), ("train", len(history_days), "в train")):
        missing = [p for p in pairs if p not in per_pair[name]]
        partial = [p for p in pairs if p in per_pair[name] and per_pair[name][p] != needed]
        chosen[name] = {"missing": len(missing), "incomplete": len(partial),
                        "examples": [list(p) for p in (missing + partial)[:5]]}
        if missing:
            problems.append(f"выбранных пар нет {title}: {len(missing)}")
        if partial:
            problems.append(f"у выбранных пар не все даты {title}: {len(partial)}")
    report["selected_pairs"] = {"count": len(pairs), **chosen}
    longest = max(*config["four_week_mean_lags"], 7)
    report["longest_lag_days"] = longest
    report["history_covers_lags"] = test_days[0] - timedelta(days=longest) >= history_days[0]
    if not report["history_covers_lags"]:
        problems.append("не хватает истории для лагов")
    report["problems"] = problems
    return report


def main() -> None:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    report = coverage(data_path(config), eval_path(config), pt.saved_pairs(config), config)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if report["problems"]:
        sys.exit("ОСТАНОВКА до расчёта метрик")
    print("OK: покрытие подтверждено")


if __name__ == "__main__":
    main()
