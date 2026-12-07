"""Связанный двухшаговый план. Это детерминированная эвристика, не глобальный оптимум.

Шаг 1: подтверждённые партии по одной упаковке семье с наименьшим покрытием,
из подходящих партий берётся ближайшая по сроку (FEFO).
Шаг 2: остаточный дефицит закрывается самой дешёвой допустимой покупкой
в пределах общего остатка бюджета, с учётом помощи из шага 1.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction

from app.models import SOURCE_BATCH, SOURCE_PURCHASE, Batch, Household, Offer
from app.rules import batch_reasons, product_reasons, safe_offers


@dataclass
class Draft:
    lines: list[dict]
    exclusions: list[dict]
    deficits: list[dict]
    purchase_total_kopecks: int


def build_plan(
    households: list[Household],
    batches: list[Batch],
    offers: list[Offer],
    already_covered: dict[tuple[str, str], int],
    budget_left_kopecks: int,
    handover_at: datetime,
) -> Draft:
    households = sorted(households, key=lambda h: h.id)
    by_id = {h.id: h for h in households}
    required = {(h.id, n.category): n.required_packs for h in households for n in h.needs}
    covered = {k: min(already_covered.get(k, 0), v) for k, v in required.items()}

    exclusions = []
    usable = []
    for batch in sorted(batches, key=lambda b: (b.expires_at, b.id)):
        reasons = batch_reasons(batch, handover_at)
        if reasons:
            exclusions.append({"batch_id": batch.id, "household_id": None, "reasons": reasons})
            continue
        usable.append(batch)
        for h in households:
            if (h.id, batch.sku.category) in required:
                reasons = product_reasons(batch.sku, batch.allergens, h)
                if reasons:
                    exclusions.append(
                        {"batch_id": batch.id, "household_id": h.id, "reasons": reasons}
                    )

    stock = {b.id: b.available_packs for b in usable}
    packs: Counter = Counter()  # (household, category, sku, source, batch, price) -> упаковки

    def priority(key: tuple[str, str]):
        hid, category = key
        own = [k for k in required if k[0] == hid]
        total = sum(Fraction(covered[k], required[k]) for k in own) / len(own)
        return (total, Fraction(covered[key], required[key]), hid, category)

    def allocate(pick) -> None:
        while True:
            open_keys = sorted((k for k in required if covered[k] < required[k]), key=priority)
            for key in open_keys:
                choice = pick(key)
                if choice:
                    packs[(*key, *choice)] += 1
                    covered[key] += 1
                    break
            else:
                return

    def from_batches(key):
        hid, category = key
        for b in usable:
            if (
                stock[b.id] > 0
                and b.sku.category == category
                and not product_reasons(b.sku, b.allergens, by_id[hid])
            ):
                stock[b.id] -= 1
                return (b.sku_id, SOURCE_BATCH, b.id, 0)
        return None

    budget = budget_left_kopecks

    def from_purchases(key):
        nonlocal budget
        hid, category = key
        options = safe_offers(offers, category, by_id[hid])
        if options and options[0].price_kopecks <= budget:
            budget -= options[0].price_kopecks
            return (options[0].sku_id, SOURCE_PURCHASE, None, options[0].price_kopecks)
        return None

    allocate(from_batches)
    allocate(from_purchases)

    lines = [
        dict(
            household_id=hid,
            category=category,
            sku_id=sku_id,
            source=source,
            batch_id=batch_id,
            unit_price_kopecks=price,
            packs=count,
        )
        for (hid, category, sku_id, source, batch_id, price), count in sorted(
            packs.items(), key=lambda item: tuple(str(x) for x in item[0])
        )
    ]
    deficits = [
        {
            "household_id": hid,
            "category": category,
            "missing_packs": required[(hid, category)] - covered[(hid, category)],
            "reason": "budget_insufficient"
            if safe_offers(offers, category, by_id[hid])
            else "no_safe_product",
        }
        for hid, category in sorted(required)
        if covered[(hid, category)] < required[(hid, category)]
    ]
    return Draft(lines, exclusions, deficits, budget_left_kopecks - budget)
