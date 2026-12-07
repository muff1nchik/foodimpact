"""Прогноз на один день, SeasonalNaive против CatBoost. Одна команда:

    uv run python -m experiments.forecast_h1.run

Все файлы, кроме timings.csv, детерминированы. Финальный период не оценивается.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path

from experiments.backtest import errors
from experiments.forecast_h1.model import build_histories, evaluate, spread
from experiments.report import number, table
from experiments.run import write_csv, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "experiments" / "results" / "block2-forecast-h1"


def metrics(rows: list[dict], model: str) -> dict:
    result = errors([(r[model], r["actual"]) for r in rows])
    rounded = errors([(int(r[model] + 0.5), r["actual"]) for r in rows])
    return {
        "n": result["n"],
        "actual_sum": result["actual_sum"],
        "abs_error_sum": round(result["abs_error_sum"], 6),
        "mae": result["mae"],
        "wape": result["wape"],
        "bias": round(sum(r[model] - r["actual"] for r in rows) / len(rows), 6),
        "mae_rounded_packs": rounded["mae"],
    }


def select(overall: dict) -> dict:
    """Критерий из config.selection_rule. Порядок кортежа задаёт выбор при равенстве."""
    config = min(("C2", "C1"), key=lambda name: round(overall[name]["mae"], 6))
    winner = min(("SeasonalNaive", config), key=lambda name: round(overall[name]["mae"], 6))
    return {
        "selected_catboost": config,
        "validation_winner": winner,
        "mae_change_packs_vs_naive": round(overall[config]["mae"] - overall["SeasonalNaive"]["mae"], 6),
    }


def summarize(config: dict, predictions: list[dict]) -> dict:
    models = ["SeasonalNaive", *config["candidates"]]

    def block(rows):
        return {m: metrics(rows, m) for m in models}

    def by(key):
        values = list(dict.fromkeys(r[key] for r in predictions))
        return {str(v): block([r for r in predictions if r[key] == v]) for v in values}

    slices = {}
    for label, series in config["analysis_slices"].items():
        rows = [r for r in predictions if r["series"] == series]
        slices[label] = {
            "series": series,
            "all_days": block(rows),
            # Справочная величина для анализа, не участвует в выборе.
            "always_zero_mae": errors([(0, r["actual"]) for r in rows])["mae"],
        }
        for part, chosen in (("zero_actual_days", [r for r in rows if r["actual"] == 0]),
                             ("positive_actual_days", [r for r in rows if r["actual"] > 0])):
            if chosen:
                slices[label][part] = block(chosen)
    overall = block(predictions)
    by_window = by("window")
    cells = {}
    for r in predictions:
        cells.setdefault((r["seed"], r["series"], r["window"]), []).append(r)
    wins = {}
    for name in config["candidates"]:
        deltas = [metrics(c, name)["mae"] - metrics(c, "SeasonalNaive")["mae"] for c in cells.values()]
        wins[name] = {"better": sum(d < -1e-9 for d in deltas), "equal": sum(abs(d) <= 1e-9 for d in deltas),
                      "worse": sum(d > 1e-9 for d in deltas)}
    return {
        "overall": overall,
        "by_window": by_window,
        "by_series": by("series"),
        "window_mae_spread": {m: spread([w[m]["mae"] for w in by_window.values()]) for m in models},
        "slices": slices,
        "cells_vs_naive": wins,
        "selection": select(overall),
    }


def render(config: dict, summary: dict, windows: list[dict]) -> str:
    models = ["SeasonalNaive", *config["candidates"]]

    def rows(block):
        return [[m, number(b["mae"]), number(b["wape"]), f"{b['bias']:+.3f}", number(b["mae_rounded_packs"]),
                 b["n"], b["actual_sum"]] for m, b in ((m, block[m]) for m in models)]

    header = ["Модель", "MAE, уп.", "WAPE", "Смещение, уп.", "MAE после округления", "Точек", "Сумма фактов"]
    s = summary["selection"]
    start = date.fromisoformat(config["data"]["start_date"])
    final = start + timedelta(days=config["data"]["final_period_start_day"])
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        f"Все данные синтетические. Задача: {config['task']}. Критерий выбора: {config['selection_rule']}.\n",
        f"Финальный период с {final.isoformat()} не оценивался. Смещение = прогноз − факт.\n",
        "## Все точки проверки\n",
        table(header, rows(summary["overall"])),
        f"Выбранная конфигурация CatBoost: **{s['selected_catboost']}**; победитель на проверке: "
        f"**{s['validation_winner']}**; изменение MAE относительно SeasonalNaive: "
        f"{s['mae_change_packs_vs_naive']:+.3f} уп.\n",
        "## Окна\n",
        table(["Окно", "Обучение", "Ранняя остановка", "Оценка", "Деревьев C1 / C2", "Итераций пройдено C1 / C2"],
              [[w["window"], " … ".join(w["train_targets"]), " … ".join(w["early_stopping_targets"]),
                " … ".join(w["evaluation_targets"]),
                " / ".join(str(w["models"][m]["trees_used"]) for m in config["candidates"]),
                " / ".join(str(w["models"][m]["iterations_run"]) for m in config["candidates"])]
               for w in windows]),
        table(["Окно", *[f"MAE {m}" for m in models]],
              [[key, *[number(b[m]["mae"]) for m in models]] for key, b in summary["by_window"].items()]),
        "## Ряды (названия используются только для анализа)\n",
    ]
    for series, block in summary["by_series"].items():
        parts += [f"### {series}\n", table(header, rows(block))]
    parts.append("## Редкий и нулевой спрос по дням\n")
    for label, data in summary["slices"].items():
        parts.append(f"Справочно, не кандидат: прогноз «всегда 0» на ряде {data['series']} дал бы MAE "
                     f"{number(data['always_zero_mae'])}.\n")
        for part in ("zero_actual_days", "positive_actual_days"):
            if part in data:
                parts += [f"### {data['series']}, {'дни без продаж' if part.startswith('zero') else 'дни с продажами'}\n",
                          table(header, rows(data[part]))]
    parts.append("## Против SeasonalNaive по ячейкам seed × ряд × окно\n")
    parts.append(table(["Модель", "MAE ниже", "Равна", "Выше"],
                       [[m, w["better"], w["equal"], w["worse"]] for m, w in summary["cells_vs_naive"].items()]))
    parts.append(
        "## Ограничения\n\n"
        "- Простые синтетические ряды; на реальный спрос выводы не переносятся.\n"
        "- Конфигурация выбрана по тем же окнам, на которых показана, поэтому оценка выбранной модели оптимистична.\n"
        "- Модель внутри окна не переобучается; дни ранней остановки в обучение деревьев не входят.\n"
        "- Нет остатков и признака пустой полки: нулевые продажи не отличаются от отсутствия товара.\n"
        "- Влияние прогноза на план распределения не измерялось.\n"
    )
    return "\n".join(parts)


def cpu_name() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor()


def run(config_path: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    predictions, windows, timings = evaluate(config, build_histories(config["data"]))
    summary = summarize(config, predictions)
    write_json(out / "config.json", config)
    write_json(out / "windows.json", windows)
    write_csv(out / "predictions.csv", predictions)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render(config, summary, windows), encoding="utf-8")
    sources = sorted([ROOT / "app" / "forecast.py", ROOT / "experiments" / "backtest.py", *HERE.glob("*.py")])
    write_json(out / "manifest.json", {
        "command": "uv run python -m experiments.forecast_h1.run",
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("catboost", "numpy", "pandas", "scipy")},
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    })
    names = sorted(p.name for p in out.iterdir() if p.name not in ("timings.csv", "checksums.sha256"))
    (out / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    total = time.perf_counter() - started
    write_csv(out / "timings.csv", [*timings, {"window": "all", "model": "whole_run", "fit_seconds": f"{total:.4f}"}])
    for name in config["candidates"]:
        seconds = sum(float(t["fit_seconds"]) for t in timings if t["model"] == name)
        print(f"{name}: обучение 4 окон {seconds:.2f} с")
    print(f"весь прогон {total:.2f} с; точек {len(predictions)}; {summary['selection']}; результаты: {out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.config, args.out)


if __name__ == "__main__":
    main()
