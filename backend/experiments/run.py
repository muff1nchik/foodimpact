"""Одна команда первого прохода блока 2:

    uv run python -m experiments.run --out experiments/results/block2-pass1

Не требует базы и сети. Все файлы, кроме timings.csv, детерминированы.
"""

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

from experiments.backtest import run_backtest
from experiments.metrics import evaluate
from experiments.report import render
from experiments.scenarios import build_world
from experiments.strategies import STRATEGIES

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_METRICS = (
    "coverage_mean", "coverage_min", "coverage_p25", "deficit_packs", "spent_kopecks",
    "batch_packs_given", "near_expiry_packs_left", "violations",
)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: "" if v is None else v for k, v in row.items()} for row in rows)


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_allocation(config: dict):
    runs, lines_out, inputs, timings = [], [], [], []
    for scenario, params in config["scenarios"].items():
        if "not_applicable" in params:
            runs += [
                dict(scenario=scenario, strategy=name, seed=None, status="not_applicable",
                     reason=params["not_applicable"])
                for name in STRATEGIES
            ]
            continue
        for seed in config["seeds"]:
            world = build_world(config, params, seed)
            inputs.append(dict(scenario=scenario, seed=seed, **world.to_dict()))
            for name, strategy in STRATEGIES.items():
                started = time.perf_counter()
                lines = strategy(world)
                elapsed = time.perf_counter() - started
                runs.append(dict(scenario=scenario, strategy=name, seed=seed, status="ok", reason=None,
                                 **evaluate(world, lines, config["near_expiry_hours"])))
                timings.append(dict(scenario=scenario, strategy=name, seed=seed, seconds=f"{elapsed:.6f}"))
                lines_out += [
                    dict(scenario=scenario, strategy=name, seed=seed, household_id=l.household_id,
                         category=l.category, sku_id=l.sku_id, source=l.source, batch_id=l.batch_id,
                         packs=l.packs, unit_price_kopecks=l.unit_price_kopecks)
                    for l in lines
                ]
    return runs, lines_out, inputs, timings


def summarize(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["status"] == "ok"]
    table, paired = [], []
    for scenario in dict.fromkeys(r["scenario"] for r in ok):
        by = {name: {r["seed"]: r for r in ok if r["scenario"] == scenario and r["strategy"] == name}
              for name in STRATEGIES}
        for name, rows in by.items():
            entry = dict(scenario=scenario, strategy=name, runs=len(rows))
            for metric in SUMMARY_METRICS:
                values = [r[metric] for r in rows.values()]
                entry[metric] = {
                    "mean": round(statistics.fmean(values), 6),
                    "stdev": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
                    "min": min(values), "max": max(values),
                }
            table.append(entry)
        for other in (n for n in STRATEGIES if n != "current"):
            for metric in ("coverage_mean", "coverage_min"):
                deltas = [by["current"][s][metric] - by[other][s][metric] for s in by["current"]]
                paired.append(dict(
                    scenario=scenario, versus=other, metric=metric,
                    current_better=sum(d > 1e-9 for d in deltas),
                    equal=sum(abs(d) <= 1e-9 for d in deltas),
                    current_worse=sum(d < -1e-9 for d in deltas),
                    mean_delta=round(statistics.fmean(deltas), 6),
                ))
    skipped = {r["scenario"]: r["reason"] for r in runs if r["status"] == "not_applicable"}
    return dict(table=table, paired=paired, not_applicable=skipped, runs_ok=len(ok),
                violations_total=sum(r["violations"] for r in ok))


def run(config_path: Path, out: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    predictions, windows, forecast = run_backtest(config["forecast"])
    runs, lines, inputs, timings = run_allocation(config["allocation"])
    allocation = summarize(runs)

    write_json(out / "config.json", config)
    write_csv(out / "forecast_predictions.csv", predictions)
    write_csv(out / "forecast_windows.csv", windows)
    write_csv(out / "allocation_runs.csv", runs)
    write_csv(out / "allocation_lines.csv", lines)
    (out / "allocation_inputs.jsonl").write_text(
        "".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in inputs), encoding="utf-8"
    )
    write_json(out / "summary.json", dict(forecast=forecast, allocation=allocation))
    (out / "report.md").write_text(render(config, forecast, allocation), encoding="utf-8")
    sources = sorted([*ROOT.glob("app/*.py"), *ROOT.glob("experiments/*.py")])
    write_json(out / "manifest.json", {
        "command": "uv run python -m experiments.run",
        "python": platform.python_version(),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    })
    names = sorted(p.name for p in out.iterdir() if p.name not in ("timings.csv", "checksums.sha256"))
    (out / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names)
    )
    write_csv(out / "timings.csv", timings)
    print(f"прогнозов: {len(predictions)}; прогонов распределения: {allocation['runs_ok']}; "
          f"нарушений: {allocation['violations_total']}; результаты: {out}")
    if allocation["violations_total"]:
        raise SystemExit("есть нарушения жёстких ограничений")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "results" / "block2-pass1")
    args = parser.parse_args()
    run(args.config, args.out)


if __name__ == "__main__":
    main()
