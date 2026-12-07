"""Финальная проверка на eval: покрытие, остановки и повторяемость на искусственных данных."""

import copy
import csv
import filecmp
import json
import random
from datetime import timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.freshretail.fetch import sha256
from experiments.freshretail_eval import check, run as ev, verify as vr
from experiments.freshretail_test import run as pt
from tests.test_freshretail import PAIRS, day, write

CONFIG = json.loads((ev.HERE / "config.json").read_text(encoding="utf-8"))
USED = PAIRS[:8]


def write_eval(path, days=range(90, 97), pairs=PAIRS, change=None, skip=None, duplicate=False, keys_only=False):
    rows = []
    for store, product in pairs:
        for index in days:
            if skip == (store, product, index):
                continue
            rng = random.Random(f"{store}:{product}:{index}")
            sale = rng.choice([0.0, 0.3, 1.1, 2.4]) + (0.5 if index % 7 in (2, 3) else 0.0)
            hours = [1 if h >= 20 and index % 5 == 0 else 0 for h in range(24)]
            if change:
                sale, hours = change(index, sale, hours)
            row = dict(city_id=0, store_id=store, product_id=product, dt=day(index).isoformat())
            if not keys_only:
                row |= dict(sale_amount=sale, stock_hour6_22_cnt=sum(hours[6:22]), hours_stock_status=hours)
            rows.append(row)
    if duplicate:
        rows.append(rows[0])
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def small(tmp_path, train, test) -> dict:
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("store_id,product_id\n" + "".join(f"{s},{p}\n" for s, p in USED), encoding="utf-8")
    config = copy.deepcopy(CONFIG)
    config["dataset"] |= {"sha256": sha256(train), "eval_sha256": sha256(test)}
    config["pairs"] = {"file": str(pairs), "sha256": sha256(pairs), "count": len(USED)}
    config["c2_params"]["iterations"] = 30
    return config


def test_protocol_keeps_model_pairs_and_boundaries():
    public = json.loads((pt.HERE / "config.json").read_text(encoding="utf-8"))
    for key in ("pairs", "c2_params", "features", "categorical_features", "four_week_mean_lags"):
        assert CONFIG[key] == public[key]
    assert CONFIG["dataset"]["revision"] == public["dataset"]["revision"]
    assert CONFIG["c2_params"]["iterations"] == 303 and not CONFIG["c2_params"]["use_best_model"]
    p = pt.periods(CONFIG)
    assert (p["train_targets"][0], p["train_targets"][-1], len(p["train_targets"])) == (day(7), day(89), 83)
    assert (p["test_targets"][0], p["test_targets"][-1], len(p["test_targets"])) == (day(90), day(96), 7)


def test_coverage_needs_only_keys_and_accepts_continuation(tmp_path):
    train = write(tmp_path / "train.parquet")
    test = write_eval(tmp_path / "eval.parquet", keys_only=True)
    report = check.coverage(train, test, USED, CONFIG)
    assert report["problems"] == [] and report["overlap_dates"] == []
    assert report["selected_pairs"]["eval"] == {"missing": 0, "incomplete": 0, "examples": []}


@pytest.mark.parametrize("fault, expected", [
    (dict(days=range(89, 96)), "пересекаются"),
    (dict(days=range(91, 98)), "не начинается"),
    (dict(days=[90, 91, 93, 94, 95, 96, 97]), "пропуски в календаре"),
    (dict(days=range(90, 96)), "даты eval отличаются"),
    (dict(pairs=PAIRS[1:]), "выбранных пар нет в eval"),
    (dict(skip=(0, 10, 93)), "не все даты в eval"),
    (dict(duplicate=True), "повторы"),
])
def test_faulty_eval_stops_before_metrics(tmp_path, monkeypatch, fault, expected):
    train, test = write(tmp_path / "train.parquet"), write_eval(tmp_path / "eval.parquet", **fault)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(small(tmp_path, train, test)), encoding="utf-8")
    monkeypatch.setattr(ev, "forecasts", lambda *a: pytest.fail("прогнозы не должны строиться"))
    with pytest.raises(SystemExit, match=expected):
        ev.run(config, train, test, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change_from", [90, 93, 96])
def test_eval_history_updates_daily_without_future_leak(tmp_path, change_from):
    train = write(tmp_path / "train.parquet")
    base = write_eval(tmp_path / "a.parquet")
    changed = write_eval(tmp_path / "b.parquet",
                         change=lambda i, s, h: (s + 50, [1] * 24) if i >= change_from else (s, h))
    results = [ev.forecasts(small(tmp_path, train, path), train, path, USED) for path in (base, changed)]
    keep = ("store_id", "product_id", "date", *pt.FEATURES, "FourWeekMean", "C2")
    until = day(change_from).isoformat()
    before, after = ([tuple(r[k] for k in keep) for r in rows if r["date"] <= until] for rows, *_ in results)
    assert before == after
    assert results[0][1] == results[1][1] and results[0][1]["train_rows"] == 83 * len(USED)
    if change_from < 96:
        following = (day(change_from) + timedelta(days=1)).isoformat()
        old, new = ([r["lag_1"] for r in rows if r["date"] == following] for rows, *_ in results)
        assert new == pytest.approx([v + 50 for v in old])


def test_runs_repeat_verify_passes_and_tampering_is_caught(tmp_path):
    train, test = write(tmp_path / "train.parquet"), write_eval(tmp_path / "eval.parquet")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(small(tmp_path, train, test)), encoding="utf-8")
    summary = ev.run(config, train, test, tmp_path / "one")
    ev.run(config, train, test, tmp_path / "two")
    names = sorted(f.name for f in (tmp_path / "one").iterdir() if f.name != "timings.csv")
    match, mismatch, failed = filecmp.cmpfiles(tmp_path / "one", tmp_path / "two", names, shallow=False)
    assert match == names and not mismatch and not failed
    assert summary["combined"]["official_eval"]["predictions"] == len(USED) * 7
    assert (summary["combined"]["validation"]["predictions"], summary["combined"]["public_test"]["predictions"]) == (14000, 7000)
    assert vr.verify(tmp_path / "one", train, test) == []

    # сырые данные другие, а сохранённые прогнозы прежние
    other = write_eval(tmp_path / "other.parquet", change=lambda i, s, h: (s + 1, h))
    assert vr.check_raw(tmp_path / "one", train, other)
    path = tmp_path / "two" / "by_pair.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0]["mae_c2"] = "9.0"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert vr.verify(tmp_path / "two", train, test)


def test_verification_handles_a_pair_without_sales(tmp_path):
    train = write(tmp_path / "train.parquet")
    test = write_eval(tmp_path / "eval.parquet", change=lambda i, sale, hours: (0.0, hours))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(small(tmp_path, train, test)), encoding="utf-8")
    ev.run(config, train, test, tmp_path / "out")
    assert vr.stats(vr.read(tmp_path / "out" / "predictions.csv"))["C2"]["wape"] is None
