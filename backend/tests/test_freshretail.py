"""Проверки без сети и без скачанного датасета: маленький искусственный parquet."""

import copy
import filecmp
import json
import random
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.forecast_h1 import model as h1
from experiments.freshretail import data, run as fr
from experiments.freshretail.fetch import sha256

CONFIG = json.loads((fr.HERE / "config.json").read_text(encoding="utf-8"))
FIRST = date(2024, 3, 28)
PAIRS = [(store, product) for store in range(3) for product in range(10, 14)]


def day(index: int) -> date:
    return FIRST + timedelta(days=index)


def write(path: Path, change=None, skip=None, duplicate=False) -> Path:
    rows = []
    for store, product in PAIRS:
        for index in range(90):
            if skip == (store, product, index):
                continue
            rng = random.Random(f"{store}:{product}:{index}")
            sale = rng.choice([0.0, 0.3, 1.1, 2.4]) + (0.5 if index % 7 in (2, 3) else 0.0)
            hours = [1 if h >= 20 and index % 5 == 0 else 0 for h in range(24)]
            if change:
                sale, hours = change(index, sale, hours)
            rows.append(dict(city_id=0, store_id=store, product_id=product, dt=day(index).isoformat(),
                             sale_amount=sale, stock_hour6_22_cnt=sum(hours[6:22]), hours_stock_status=hours))
    if duplicate:
        rows.append(rows[0])
    random.Random(1).shuffle(rows)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=100)
    return path


def small(path: Path) -> dict:
    config = copy.deepcopy(CONFIG)
    config["sample"]["pairs"] = 8
    config["common_params"]["iterations"] = 40
    config["dataset"]["sha256"] = sha256(path)
    return config


def predictions(path: Path):
    config = small(path)
    p = fr.periods(config)
    chosen = data.sample_pairs(data.all_pairs(path), 8, config["sample"]["seed"])
    sales, stock = data.load(path, [(s, q) for s, q, _ in chosen], p["first"], p["last_visible"])
    rows, training, _ = fr.predict(config, sales, stock)
    return rows, training, sales


def forecasts(rows, up_to: date):
    keep = ("store_id", "product_id", "date", *h1.FEATURES, "FourWeekMean", "C2", "Blend")
    return [tuple(r[k] for k in keep) for r in rows if r["date"] <= up_to.isoformat()]


def test_boundaries_and_model_settings_are_as_agreed():
    p = fr.periods(CONFIG)
    assert (p["first"], p["last_visible"]) == (day(0), day(82))
    assert (p["train_targets"][0], p["train_targets"][-1]) == (day(7), day(54))
    assert (p["early_stopping_targets"][0], p["early_stopping_targets"][-1]) == (day(55), day(68))
    assert (p["validation_targets"][0], p["validation_targets"][-1]) == (day(69), day(82))
    assert CONFIG["calendar"]["public_test_reserved"] == [day(83).isoformat(), day(89).isoformat()]
    synthetic = json.loads((Path(h1.__file__).parent / "config.json").read_text(encoding="utf-8"))
    assert CONFIG["candidates"]["C2"] == synthetic["candidates"]["C2"]
    for key in ("features", "categorical_features", "common_params"):
        assert CONFIG[key] == synthetic[key]


def test_sample_is_stable_and_order_independent():
    first = data.sample_pairs(PAIRS, 5, 20261204)
    assert first == data.sample_pairs(list(reversed(PAIRS)) + PAIRS[:3], 5, 20261204)
    assert first != data.sample_pairs(PAIRS, 5, 1)
    assert [h for *_, h in first] == sorted(h for *_, h in first)
    assert data.pair_hash(20261204, 1, 2) == data.pair_hash(20261204, 1, 2)


@pytest.mark.parametrize("change_from", [69, 75, 82])
def test_future_sales_and_stock_do_not_change_made_forecasts(tmp_path, change_from):
    base = write(tmp_path / "a.parquet")
    changed = write(tmp_path / "b.parquet", change=lambda i, s, h: (s + 50, [1] * 24) if i >= change_from else (s, h))
    before, after = predictions(base), predictions(changed)
    assert forecasts(after[0], day(change_from)) == forecasts(before[0], day(change_from))
    assert forecasts(before[0], day(change_from))
    assert after[1] == before[1]  # изменения внутри validation не затрагивают модель


def test_reserved_days_never_enter_the_experiment(tmp_path):
    base = write(tmp_path / "a.parquet")
    changed = write(tmp_path / "b.parquet", change=lambda i, s, h: (999.0, [1] * 24) if i >= 83 else (s, h))
    before, after = predictions(base), predictions(changed)
    assert before[0] == after[0] and before[1] == after[1]
    assert max(max(h) for h in after[2].values()) == day(82)


def test_target_day_stock_is_not_a_feature(tmp_path):
    base = write(tmp_path / "a.parquet")
    changed = write(tmp_path / "b.parquet", change=lambda i, s, h: (s, [1] * 24))
    before, after = predictions(base)[0], predictions(changed)[0]
    assert forecasts(before, day(82)) == forecasts(after, day(82))
    assert all(r["stock_hour6_22_cnt"] == 16 for r in after)


def test_calendar_problems_stop_the_run(tmp_path):
    assert data.check_calendar(write(tmp_path / "ok.parquet"), 90)["pairs"] == len(PAIRS)
    with pytest.raises(data.CalendarError):
        data.check_calendar(write(tmp_path / "gap.parquet", skip=(1, 11, 40)), 90)
    with pytest.raises(data.CalendarError):
        data.check_calendar(write(tmp_path / "dup.parquet", duplicate=True), 90)


def test_blend_selection_and_availability_slices(tmp_path):
    config = small(write(tmp_path / "a.parquet"))
    rows = predictions(tmp_path / "a.parquet")[0]
    assert len(rows) == 8 * 14
    for r in rows:
        assert r["Blend"] == pytest.approx((r["FourWeekMean"] + r["C2"]) / 2, abs=1e-6)
    summary = fr.summarize(config, rows)
    full, absent = summary["availability"]["full"]["C2"], summary["availability"]["absent"]["C2"]
    assert full["predictions"] + absent["predictions"] == len(rows)
    best = min(config["candidates_order"], key=lambda m: summary["overall"][m]["mae"])
    assert summary["selection"]["winner"] == best


def test_two_runs_are_identical_and_wrong_file_is_refused(tmp_path):
    path = write(tmp_path / "a.parquet")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(small(path)), encoding="utf-8")
    fr.run(config, path, tmp_path / "one")
    fr.run(config, path, tmp_path / "two")
    names = sorted(f.name for f in (tmp_path / "one").iterdir() if f.name != "timings.csv")
    match, mismatch, failed = filecmp.cmpfiles(tmp_path / "one", tmp_path / "two", names, shallow=False)
    assert match == names and not mismatch and not failed
    other = write(tmp_path / "other.parquet", change=lambda i, s, h: (s + 1, h))
    with pytest.raises(SystemExit):
        fr.run(config, other, tmp_path / "three")
