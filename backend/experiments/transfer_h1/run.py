"""Однодневный прогноз и решение о передаче излишка: продажи реальные, остатки и передачи смоделированы.

    uv run python -I experiments/transfer_h1/run.py --out КАТАЛОГ    # повтор для сверки
    uv run python -I experiments/transfer_h1/verify.py

Используются только сохранённые прогнозы FreshRetailNet (public test и official eval); модели не
обучаются. Правила зафиксированы в config.json до расчёта. Без --out результаты пишутся в
experiments/results/transfer-h1-pass1 и повторно не перезаписываются.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import csv
import hashlib
import json
import math
import platform

from experiments.report import number, table
from experiments.run import write_csv, write_json

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "results" / "transfer-h1-pass1"
BASE, MODEL = "FourWeekMean", "C2"
NAMES = {BASE: "Среднее четырёх недель", MODEL: "CatBoost C2"}
PERIODS = {"public_test": "Public test, 19–25.06.2024", "official_eval": "Официальный eval, 26.06–02.07.2024"}
SLICES = {"full": "Полное наличие с 6 до 22 (основной срез)",
          "full_24h": "Дополнительно: ни часа отсутствия за 24 часа",
          "all_days": "Дополнительно: все дни (в дни отсутствия продажи занижены)"}


def transfer(stock: float, forecast: float) -> float:
    """Решение накануне: факт прогнозируемого дня сюда не передаётся."""
    return max(stock - forecast, 0.0)


def outcome(stock: float, proposed: float, actual: float) -> dict:
    """Оценка уже принятого решения по фактическим продажам."""
    needed = min(actual, stock) - min(actual, stock - proposed)
    spare = max(stock - actual, 0.0)
    return {
        "transfer": proposed,
        "needed_for_sales": needed,
        "transferred_spare": proposed - needed,
        "spare_left": spare - (proposed - needed),
        "spare": spare,
        "shortage_anyway": max(actual - stock, 0.0),
    }


def load(spec: dict) -> list[dict]:
    path = ROOT / spec["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise SystemExit(f"сохранённые прогнозы изменены: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        return [dict(store_id=int(r["store_id"]), product_id=int(r["product_id"]), date=r["date"],
                     actual=float(r["actual"]), mean_7=float(r["mean_7"]), FourWeekMean=float(r[BASE]),
                     C2=float(r[MODEL]), full=int(r["stock_hour6_22_cnt"]) == 0,
                     full_24h=int(r["out_of_stock_hours_24"]) == 0) for r in csv.DictReader(f)]


def simulate(rows: list[dict], multiplier: float) -> list[dict]:
    result = []
    for r in rows:
        stock = multiplier * r["mean_7"]
        item = dict(r, stock=stock)
        for method in (BASE, MODEL):
            item[method + "_outcome"] = outcome(stock, transfer(stock, r[method]), r["actual"])
        result.append(item)
    return result


def aggregate(rows: list[dict], method: str, tolerance: float) -> dict:
    found = [r[method + "_outcome"] for r in rows]

    def total(key):
        return math.fsum(o[key] for o in found)

    n = len(found)
    moved, needed, spare = total("transfer"), total("needed_for_sales"), total("spare")
    transfer_days = sum(o["transfer"] > tolerance for o in found)
    excess_days = sum(o["needed_for_sales"] > tolerance for o in found)
    return {
        "pair_days": n,
        "stock": math.fsum(r["stock"] for r in rows),
        "sales": math.fsum(r["actual"] for r in rows),
        "zero_stock_days": sum(r["stock"] <= tolerance for r in rows),
        "transfer": moved,
        "needed_for_sales": needed,
        "transferred_spare": total("transferred_spare"),
        "spare": spare,
        "spare_left": total("spare_left"),
        "shortage_anyway": total("shortage_anyway"),
        "transfer_error": needed + total("spare_left"),
        "transfer_days": transfer_days,
        "excess_days": excess_days,
        "excess_share": excess_days / n,
        "excess_share_of_transfer_days": excess_days / transfer_days if transfer_days else None,
        "needed_share_of_transfer": needed / moved if moved else None,
        "spare_captured_share": total("transferred_spare") / spare if spare else None,
    }


def compare(base: dict, model: dict) -> dict:
    """Разности C2 - среднее четырёх недель и вывод по заранее записанному правилу."""
    delta = {k: model[k] - base[k] for k in
             ("transfer", "needed_for_sales", "transferred_spare", "spare_left", "transfer_error", "excess_share")}
    needed, spare = delta["needed_for_sales"], delta["transferred_spare"]
    eps = 1e-9
    price = None
    if abs(needed) <= eps and abs(spare) <= eps:
        verdict = "равно"
    elif needed <= eps and spare >= -eps:
        verdict = "C2 лучше по обоим"
    elif needed >= -eps and spare <= eps:
        verdict = "C2 хуже по обоим"
    else:
        verdict = ("компромисс: C2 меньше забирает нужного и меньше передаёт свободного" if needed < 0
                   else "компромисс: C2 передаёт больше свободного и больше забирает нужного")
        price = abs(spare) / abs(needed)
    return {"delta": delta, "verdict": verdict, "spare_per_needed": price}


def volume_matched(rows: list[dict], tolerance: float) -> dict | None:
    """Диагностика: прогноз среднего четырёх недель × m так, чтобы объём передачи равнялся объёму C2.
    m подбирается только по запасу и прогнозам."""
    target = math.fsum(transfer(r["stock"], r[MODEL]) for r in rows)

    def volume(m):
        return math.fsum(transfer(r["stock"], m * r[BASE]) for r in rows)

    low, high = 0.0, 1.0
    while volume(high) > target:
        high *= 2
        if high > 1e9:
            return None  # передачу при нулевых прогнозах уменьшить нельзя
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if volume(middle) > target else (low, middle)
    if not math.isclose(volume(high), target, rel_tol=1e-9, abs_tol=1e-9):
        return None
    scaled = [dict(r, scaled_outcome=outcome(r["stock"], transfer(r["stock"], high * r[BASE]), r["actual"])) for r in rows]
    matched = aggregate(scaled, "scaled", tolerance)
    model = aggregate(rows, MODEL, tolerance)
    return {
        "multiplier": high, "transfer": matched["transfer"],
        "needed_for_sales_scaled_four_week": matched["needed_for_sales"],
        "needed_for_sales_c2": model["needed_for_sales"],
        "needed_difference_c2_minus_scaled": model["needed_for_sales"] - matched["needed_for_sales"],
        "excess_share_scaled_four_week": matched["excess_share"],
        "excess_share_c2": model["excess_share"],
    }


def evaluate(config: dict) -> tuple[dict, list[dict]]:
    tolerance = config["tolerance"]
    summary, decisions = {}, []
    for period, spec in config["periods"].items():
        rows = load(spec)
        summary[period] = {"input_rows": len(rows), "scenarios": {}}
        for multiplier in config["stock_scenarios"]:
            simulated = simulate(rows, multiplier)
            chosen = {"full": [r for r in simulated if r["full"]],
                      "full_24h": [r for r in simulated if r["full_24h"]],
                      "all_days": simulated}
            blocks = {}
            for name, part in chosen.items():
                methods = {m: aggregate(part, m, tolerance) for m in (BASE, MODEL)}
                blocks[name] = {"methods": methods, "comparison": compare(methods[BASE], methods[MODEL]),
                                "volume_matched": volume_matched(part, tolerance)}
            by_date = {}
            for day in sorted({r["date"] for r in simulated}):
                part = [r for r in chosen["full"] if r["date"] == day]
                methods = {m: aggregate(part, m, tolerance) for m in (BASE, MODEL)}
                by_date[day] = compare(methods[BASE], methods[MODEL]) | {"pair_days": len(part)}
            blocks["full_by_date"] = by_date
            summary[period]["scenarios"][str(multiplier)] = blocks
            for r in simulated:
                line = dict(period=period, scenario=multiplier, store_id=r["store_id"], product_id=r["product_id"],
                            date=r["date"], full_6_22=int(r["full"]), full_24h=int(r["full_24h"]),
                            actual=r["actual"], stock=round(r["stock"], 9))
                for method in (BASE, MODEL):
                    o = r[method + "_outcome"]
                    line[f"{method}_forecast"] = r[method]
                    for key in ("transfer", "needed_for_sales", "transferred_spare", "spare_left"):
                        line[f"{method}_{key}"] = round(o[key], 9)
                line["shortage_anyway"] = round(r[BASE + "_outcome"]["shortage_anyway"], 9)
                decisions.append(line)
    return summary, decisions


def amount(value: float) -> str:
    return number(value, 1)


def share(value) -> str:
    return "н/д" if value is None else f"{value:.1%}"


def render(config: dict, summary: dict) -> str:
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        "**Продажи реальные, остатки и передачи смоделированы.** Продажи и наличие — FreshRetailNet-50K "
        "(Dingdong-Inc, CC BY 4.0), нормализованные единицы; прогнозы сохранены прежними экспериментами. "
        "Начального остатка в датасете нет: запас задан сценариями. Ни одна передача не происходила.\n",
        f"Правила записаны {config['fixed_at']} до расчёта. {config['stock_rule']}. Решение: {config['transfer_rule']}.\n",
        "Столбцы: «пригодилось бы» — часть переданного, на которую в магазине нашлись бы продажи; «свободного "
        "оставлено» — товар сверх фактических продаж, который можно было передать, но оставили; «избыточная "
        f"передача» — доля товаро-дней (пара × дата), где «пригодилось бы» больше {config['tolerance']}.\n",
    ]
    for period, title in PERIODS.items():
        blocks = summary[period]["scenarios"]
        for name, heading in SLICES.items():
            first = next(iter(blocks.values()))[name]["methods"][BASE]
            parts.append(f"## {title}. {heading}\n\n{first['pair_days']} товаро-дней, фактические продажи "
                         f"{amount(first['sales'])}.\n")
            parts.append(table(
                ["Запас", "Запас, сумма", "Свободно по факту", "Дефицит и без передачи", "Метод", "Предложено передать",
                 "Из них пригодилось бы", "Передано свободного", "Свободного оставлено", "Избыточная передача, доля дней",
                 "Доля среди дней с передачей"],
                [[f"{k} × mean_7", amount(m["stock"]), amount(m["spare"]), amount(m["shortage_anyway"]), NAMES[method],
                  amount(m["transfer"]), amount(m["needed_for_sales"]), amount(m["transferred_spare"]),
                  amount(m["spare_left"]), share(m["excess_share"]), share(m["excess_share_of_transfer_days"])]
                 for k, b in blocks.items() for method, m in b[name]["methods"].items()]))
            parts.append("Разности C2 − среднее четырёх недель:\n")
            parts.append(table(
                ["Запас", "Передача", "Пригодилось бы", "Передано свободного", "Свободного оставлено",
                 "Ошибка передачи", "Избыточные дни, п.п.", "Вывод", "Свободного за единицу нужного"],
                [[f"{k} × mean_7", *[f"{c['delta'][key]:+.1f}" for key in
                  ("transfer", "needed_for_sales", "transferred_spare", "spare_left", "transfer_error")],
                  f"{100 * c['delta']['excess_share']:+.1f}", c["verdict"], number(c["spare_per_needed"], 2)]
                 for k, b in blocks.items() for c in [b[name]["comparison"]]]))
            parts.append("Диагностика при равном объёме передачи (прогноз четырёх недель × m; не правило решения):\n")
            parts.append(table(
                ["Запас", "m", "Объём передачи", "Пригодилось бы: четыре недели × m", "Пригодилось бы: C2",
                 "C2 − четыре недели × m", "Избыточные дни: × m / C2"],
                [[f"{k} × mean_7", number(v["multiplier"], 4), amount(v["transfer"]),
                  amount(v["needed_for_sales_scaled_four_week"]), amount(v["needed_for_sales_c2"]),
                  f"{v['needed_difference_c2_minus_scaled']:+.1f}",
                  f"{share(v['excess_share_scaled_four_week'])} / {share(v['excess_share_c2'])}"]
                 if v else [f"{k} × mean_7", *["н/д"] * 6]
                 for k, b in blocks.items() for v in [b[name]["volume_matched"]]]))
        parts.append(f"## {title}. Устойчивость по датам (основной срез)\n")
        parts.append(table(
            ["Запас", "Дат", "C2 меньше забирает нужного", "C2 передаёт больше свободного", "Ошибка передачи у C2 меньше"],
            [[f"{k} × mean_7", len(d),
              sum(c["delta"]["needed_for_sales"] < 0 for c in d.values()),
              sum(c["delta"]["transferred_spare"] > 0 for c in d.values()),
              sum(c["delta"]["transfer_error"] < 0 for c in d.values())]
             for k, b in blocks.items() for d in [b["full_by_date"]]]))
    parts.append(
        "## Ограничения\n\n"
        "- Остатки, передачи и их последствия смоделированы; настоящих решений и перевозок не было.\n"
        "- Основной срез отбирается по наличию в сам прогнозируемый день. Накануне этого знать нельзя: отбор нужен "
        "только для оценки. Дни без отсутствия товара могут отличаться более низким спросом, и изъятие нужного может быть недооценено.\n"
        "- «Полное наличие» относится к часам 6–22; продажи — приближение спроса: не видно ушедших покупателей, замен "
        "и того, как изменились бы продажи при другом запасе.\n"
        "- mean_7 включает дни, когда товара могло не быть.\n"
        "- Один день: не моделируются срок годности дальше завтра, перенос остатка, минимальная партия, целые упаковки, "
        "логистика и потребность получателя. Передача считается мгновенной и полной.\n"
        "- Две соседние недели и 1000 пар; доверительные интервалы не строились. Единицы нормализованы: перевод в "
        "упаковки, деньги или спасённую еду невозможен.\n"
    )
    return "\n".join(parts)


def run(config_path: Path, out: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    summary, decisions = evaluate(config)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "summary.json", summary)
    write_csv(out / "decisions.csv", decisions)
    (out / "report.md").write_text(render(config, summary), encoding="utf-8")
    sources = [HERE / "run.py", ROOT / "experiments" / "report.py", ROOT / "experiments" / "run.py"]
    write_json(out / "manifest.json", {
        "command": "uv run python -I experiments/transfer_h1/run.py",
        "python": platform.python_version(),
        "inputs": {k: v["sha256"] for k, v in config["periods"].items()},
        "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
    })
    names = sorted(f.name for f in out.iterdir() if f.name != "checksums.sha256")
    (out / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    print(f"строк решений {len(decisions)}; результаты: {out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.resolve() == OUT.resolve() and (OUT / "summary.json").exists():
        raise SystemExit("результаты уже сохранены; для повтора укажите --out")
    run(HERE / "config.json", args.out)


if __name__ == "__main__":
    main()
