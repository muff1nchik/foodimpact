"""Сводка «Куда пойдёт помощь»: строки и дефициты одного плана, сгруппированные по пунктам выдачи.

Сводка ничего не пересчитывает и не распределяет заново: каждая упаковка строки плана
попадает ровно в один пункт — пункт её семьи. Семья без пункта попадает в группу
с pickup_point_id = None («Пункт не назначен»). Группировка идёт по текущей привязке семьи.
"""

from collections import Counter, defaultdict

from app.models import SOURCE_BATCH, Household, PickupPoint, Plan


def summarize(
    plan: Plan,
    households: list[Household],
    points: list[PickupPoint],
    batch_store: dict[str, str],
    store_names: dict[str, str],
) -> dict:
    point_of = {h.id: h.pickup_point_id for h in households}
    names = {p.id: p.name for p in points}
    members: dict[str | None, set[str]] = defaultdict(set)
    for h in households:
        members[h.pickup_point_id].add(h.id)
    helped: dict[str | None, set[str]] = defaultdict(set)
    store_packs: Counter = Counter()
    purchase_packs: Counter = Counter()
    sources: dict[str | None, Counter] = defaultdict(Counter)
    deficits: dict[str | None, Counter] = defaultdict(Counter)

    for line in plan.lines:
        point = point_of.get(line.household_id)
        helped[point].add(line.household_id)
        if line.source == SOURCE_BATCH:
            store_packs[point] += line.packs
            sources[point][batch_store[line.batch_id]] += line.packs
        else:
            purchase_packs[point] += line.packs
    for d in plan.deficits:
        deficits[point_of.get(d["household_id"])][d["category"]] += d["missing_packs"]

    order = sorted(names)
    # Группа без пункта нужна, только если в ней кто-то есть.
    if members.get(None) or helped.get(None) or deficits.get(None):
        order.append(None)
    groups = [
        dict(
            pickup_point_id=point,
            name=names.get(point),
            households_total=len(members[point] | helped[point]),
            households_helped=len(helped[point]),
            store_packs=store_packs[point],
            purchase_packs=purchase_packs[point],
            sources=[
                dict(store_id=s, store_name=store_names.get(s, s), packs=n)
                for s, n in sorted(sources[point].items())
            ],
            deficits=[dict(category=c, missing_packs=n) for c, n in sorted(deficits[point].items())],
            missing_packs=sum(deficits[point].values()),
        )
        for point in order
    ]
    return dict(
        plan_id=plan.id,
        status=plan.status,
        points=groups,
        totals=dict(
            store_packs=sum(store_packs.values()),
            purchase_packs=sum(purchase_packs.values()),
            households_helped=len({line.household_id for line in plan.lines}),
            missing_packs=sum(sum(c.values()) for c in deficits.values()),
        ),
    )


def compare(
    old: Plan,
    new: Plan,
    households: list[Household],
    points: list[PickupPoint],
    batch_store: dict[str, str],
    store_names: dict[str, str],
) -> dict:
    """«До и после пересчёта»: две сводки summarize и разница по пунктам, причина и замена.

    Все числа берутся из строк и дефицитов двух планов; причина — записанная при пересчёте
    проверка старого черновика. Распределение не пересчитывается.
    """
    before, after = (summarize(p, households, points, batch_store, store_names) for p in (old, new))
    point_of = {h.id: h.pickup_point_id for h in households}

    def kopecks(plan: Plan) -> Counter:
        total: Counter = Counter()
        for line in plan.lines:
            if line.source != SOURCE_BATCH:
                total[point_of.get(line.household_id)] += line.packs * line.unit_price_kopecks
        return total

    money = {"before": kopecks(old), "after": kopecks(new)}
    groups = {"before": {g["pickup_point_id"]: g for g in before["points"]},
              "after": {g["pickup_point_id"]: g for g in after["points"]}}
    order = list(groups["after"]) + [p for p in groups["before"] if p not in groups["after"]]

    def figures(side: str, point) -> dict:
        g = groups[side].get(point)
        return dict(
            store_packs=g["store_packs"] if g else 0,
            purchase_packs=g["purchase_packs"] if g else 0,
            purchase_kopecks=money[side][point],
            missing_packs=g["missing_packs"] if g else 0,
        )

    def missing(side: str, point) -> dict:
        g = groups[side].get(point)
        return {x["category"]: x["missing_packs"] for x in (g["deficits"] if g else [])}

    rows = []
    for point in order:
        b, a = missing("before", point), missing("after", point)
        rows.append(dict(
            pickup_point_id=point,
            name=(groups["after"].get(point) or groups["before"][point])["name"],
            before=figures("before", point),
            after=figures("after", point),
            deficits=[dict(category=c, before=b.get(c, 0), after=a.get(c, 0)) for c in sorted(b.keys() | a.keys())],
        ))

    def totals(summary: dict, plan: Plan) -> dict:
        t = summary["totals"]
        return dict(store_packs=t["store_packs"], purchase_packs=t["purchase_packs"],
                    purchase_kopecks=plan.purchase_total_kopecks, missing_packs=t["missing_packs"],
                    households_helped=t["households_helped"])

    reasons: dict[tuple, dict] = {}
    for r in new.replace_reasons or []:
        key = (r["code"], r.get("batch_id"), r.get("sku_id"), r.get("category"))
        item = reasons.setdefault(key, dict(
            code=r["code"], batch_id=r.get("batch_id"), sku_id=r.get("sku_id"), category=r.get("category"),
            store_id=batch_store.get(r.get("batch_id")), store_name=store_names.get(batch_store.get(r.get("batch_id"))),
            households=set(),
        ))
        if r.get("household_id"):
            item["households"].add(r["household_id"])

    # Замена: что изменилось у семей и категорий. direct — задеты причиной пересчёта;
    # остальные изменились косвенно (бюджет и остатки распределились заново).
    bad_batches = {r["batch_id"] for r in reasons.values() if r["batch_id"]}
    bad_skus = {r["sku_id"] for r in reasons.values() if r["sku_id"]}
    bad_needs = {(h, r["category"]) for r in reasons.values() if r["category"] for h in r["households"]}
    direct = {
        (l.household_id, l.category) for l in old.lines
        if l.batch_id in bad_batches or (l.source != SOURCE_BATCH and l.sku_id in bad_skus)
        or (l.household_id, l.category) in bad_needs
    }
    touched = sorted(direct | {(l.household_id, l.category) for p in (old, new) for l in p.lines}
                     | {(d["household_id"], d["category"]) for p in (old, new) for d in p.deficits})

    def bag(plan: Plan, household: str, cat: str) -> tuple[Counter, dict]:
        packs, price = Counter(), {}
        for l in plan.lines:
            if (l.household_id, l.category) == (household, cat):
                packs[(l.source, l.sku_id, l.batch_id)] += l.packs
                price[(l.source, l.sku_id, l.batch_id)] = l.unit_price_kopecks
        return packs, price

    def described(diff: Counter, price: dict) -> list[dict]:
        return [dict(source=src, sku_id=sku, batch_id=batch, store_id=batch_store.get(batch),
                     store_name=store_names.get(batch_store.get(batch)), packs=n,
                     kopecks=0 if src == SOURCE_BATCH else n * price[(src, sku, batch)])
                for (src, sku, batch), n in sorted(diff.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or ""))]

    def deficit(plan: Plan, household: str, cat: str) -> int:
        return sum(d["missing_packs"] for d in plan.deficits if (d["household_id"], d["category"]) == (household, cat))

    replacements = []
    for household, cat in touched:
        (ob, op), (nb, np_) = bag(old, household, cat), bag(new, household, cat)
        before_missing, after_missing = deficit(old, household, cat), deficit(new, household, cat)
        if (household, cat) not in direct and ob == nb and before_missing == after_missing:
            continue  # ничего не изменилось
        replacements.append(dict(
            household_id=household, pickup_point_id=point_of.get(household), category=cat,
            direct=(household, cat) in direct,
            removed=described(ob - nb, op), added=described(nb - ob, np_),
            missing_before=before_missing, missing_after=after_missing,
        ))
    replacements.sort(key=lambda r: (not r["direct"], r["household_id"], r["category"]))

    return dict(
        previous_plan_id=old.id,
        plan_id=new.id,
        previous_stale=bool(new.replace_reasons),
        reasons=[r | {"households": sorted(r["households"])} for r in reasons.values()],
        totals=dict(before=totals(before, old), after=totals(after, new)),
        points=rows,
        replacements=replacements,
    )
