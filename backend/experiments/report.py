def number(value, digits=3):
    return "н/д" if value is None else f"{value:.{digits}f}"


def table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines) + "\n"


def render(config: dict, forecast: dict, allocation: dict) -> str:
    o = forecast["overall"]
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        "Все данные синтетические. Результаты описывают только этот симулятор и не являются "
        "оценкой точности или пользы на реальных данных.\n",
        "## Прогноз: сезонный naïve\n",
        f"Горизонт {forecast['horizon_days']} дней от каждой отсечки, модель видит только прошлое. "
        f"Seed: {config['forecast']['seeds']}. Финальный период с {forecast['final_period']['start']} "
        "не оценивался.\n",
        f"Всего точек {o['n']}: MAE {number(o['mae'])} уп., WAPE {number(o['wape'])}.\n",
        table(["Ряд", "MAE", "WAPE", "Сумма фактов"],
              [[r["series"], number(r["mae"]), number(r["wape"]), r["actual_sum"]] for r in forecast["by_series"]]),
        table(["Отсечка", "MAE", "WAPE"],
              [[r["cutoff"], number(r["mae"]), number(r["wape"])] for r in forecast["by_cutoff"]]),
        "## Распределение\n",
        f"{allocation['runs_ok']} прогонов, seed на сценарий: {len(config['allocation']['seeds'])}. "
        f"Нарушений общего валидатора: {allocation['violations_total']}. "
        "Значения — среднее по seed (в скобках стандартное отклонение). Покрытие — средняя по семьям "
        "доля закрытой потребности по категориям. «Остаток у срока» — нераспределённые пригодные упаковки "
        f"со сроком не позже {config['allocation']['near_expiry_hours']} ч после передачи; это не измеренные списания.\n",
    ]
    rows = []
    for e in allocation["table"]:
        cell = lambda m, d=3: f"{e[m]['mean']:.{d}f} ({e[m]['stdev']:.{d}f})"
        rows.append([
            e["scenario"], e["strategy"], cell("coverage_mean"), cell("coverage_min"), cell("coverage_p25"), cell("deficit_packs", 1),
            f"{e['spent_kopecks']['mean'] / 100:.0f}", cell("batch_packs_given", 1),
            cell("near_expiry_packs_left", 1), int(e["violations"]["max"]),
        ])
    parts.append(table(["Сценарий", "Стратегия", "Покрытие", "Минимум", "Нижний квартиль", "Дефицит, уп.", "Закупки, ₽",
                        "Из партий, уп.", "Остаток у срока", "Нарушения"], rows))
    parts.append("### Текущая эвристика против остальных, попарно по seed\n")
    parts.append(table(
        ["Сценарий", "Против", "Метрика", "Лучше", "Равно", "Хуже", "Средняя разница"],
        [[p["scenario"], p["versus"], p["metric"], p["current_better"], p["equal"], p["current_worse"],
          f"{p['mean_delta']:+.3f}"] for p in allocation["paired"]],
    ))
    parts.append("### Неприменимые сценарии\n")
    parts.append("".join(f"- `{name}` — {reason}.\n" for name, reason in allocation["not_applicable"].items()))
    parts.append(
        "\n## Ограничения\n\n"
        "- Распределения вероятностей, цены и бюджет заданы нами и не откалиброваны по реальным данным.\n"
        "- Упаковки внутри категории взаимозаменяемы, каталог закупок неограничен, транспорт не моделируется.\n"
        "- Все стратегии — эвристики; оптимального эталона нет, оптимальность не утверждается.\n"
        "- Прогноз в этом проходе не влияет на распределение; бустинг и подбор параметров не запускались.\n"
    )
    return "\n".join(parts)
