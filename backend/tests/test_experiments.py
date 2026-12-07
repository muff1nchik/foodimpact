import copy
import filecmp
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from app.forecast import SeasonalNaive
from app.models import PlanLine
from experiments import backtest
from experiments.metrics import evaluate, validate
from experiments.run import ROOT, run
from experiments.scenarios import build_world
from experiments.strategies import STRATEGIES

CONFIG = json.loads((ROOT / "experiments" / "config.json").read_text(encoding="utf-8"))


def small() -> dict:
    config = copy.deepcopy(CONFIG)
    config["forecast"]["seeds"] = [101]
    config["allocation"]["seeds"] = [1, 2]
    return config


def test_wape_undefined_for_zero_actuals():
    assert backtest.errors([(2, 0), (0, 0)]) == {"n": 2, "abs_error_sum": 2, "actual_sum": 0, "mae": 1.0, "wape": None}
    assert backtest.errors([(3, 4), (5, 4)])["wape"] == 0.25


def test_forecast_never_sees_cutoff_or_later():
    start = date(2026, 1, 1)
    history = {start + timedelta(days=i): i for i in range(40)}
    cutoff = start + timedelta(days=21)
    changed = {d: (v if d < cutoff else 10_000) for d, v in history.items()}
    first = backtest.forecast_window(history, cutoff, 14, SeasonalNaive())
    second = backtest.forecast_window(changed, cutoff, 14, SeasonalNaive())
    assert [r[2] for r in first] == [r[2] for r in second]


def test_final_period_is_not_evaluated(monkeypatch):
    config = small()["forecast"]
    expected = backtest.run_backtest(config)
    start = date.fromisoformat(config["start_date"]) + timedelta(days=config["final_period_start_day"])
    original = backtest.generate_series
    monkeypatch.setattr(
        backtest, "generate_series",
        lambda *a: {d: (v if d < start else 99_999) for d, v in original(*a).items()},
    )
    assert backtest.run_backtest(config) == expected
    assert all(r["date"] < start.isoformat() for r in expected[0])
    config["validation_cutoff_days"] = [config["final_period_start_day"]]
    with pytest.raises(ValueError):
        backtest.run_backtest(config)


@pytest.mark.parametrize("scenario", [s for s, p in CONFIG["allocation"]["scenarios"].items() if "not_applicable" not in p])
def test_strategies_respect_hard_constraints_on_same_inputs(scenario):
    config = CONFIG["allocation"]
    for seed in config["seeds"]:
        world = build_world(config, config["scenarios"][scenario], seed)
        before = world.to_dict()
        for name, strategy in STRATEGIES.items():
            lines = strategy(world)
            assert validate(world, lines) == [], (name, seed)
            result = evaluate(world, lines, config["near_expiry_hours"])
            assert result["spent_kopecks"] <= world.budget_kopecks
            # Ни одна стратегия не оставляет пригодную упаковку при открытой подходящей потребности.
            assert result["batches_with_unused_usable_demand"] == 0, (name, seed)
        assert world.to_dict() == before


def test_validator_catches_broken_plans():
    config = CONFIG["allocation"]
    world = build_world(config, {}, 1)
    lines = STRATEGIES["current"](world)
    batch_line = next(l for l in lines if l.source == "batch")
    purchase = next(l for l in lines if l.source == "purchase")

    def codes(changed):
        return {v["code"] for v in validate(world, changed)}

    def edit(line, **values):
        data = {c.name: getattr(line, c.name) for c in PlanLine.__table__.columns}
        return [PlanLine(**(data | values)) if l is line else l for l in lines]

    assert "insufficient_stock" in codes(edit(batch_line, packs=10_000))
    assert "need_exceeded" in codes(edit(batch_line, packs=10_000))
    assert "invalid_quantity" in codes(edit(batch_line, packs=1.5))
    assert "budget_exceeded" in codes(edit(purchase, packs=10_000))
    assert "price_changed" in codes(edit(purchase, unit_price_kopecks=1))
    bad = next(b for b in world.batches if b.expires_at <= world.handover_at or b.status != "confirmed" or b.allergens is None)
    assert codes(edit(batch_line, batch_id=bad.id, sku_id=bad.sku_id)) & {"not_confirmed", "expired_by_handover", "allergens_unknown"}


def test_two_runs_produce_identical_metrics(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(small()), encoding="utf-8")
    run(path, tmp_path / "a")
    run(path, tmp_path / "b")
    names = sorted(p.name for p in (tmp_path / "a").iterdir() if p.name != "timings.csv")
    match, mismatch, errors = filecmp.cmpfiles(tmp_path / "a", tmp_path / "b", names, shallow=False)
    assert match == names and not mismatch and not errors
