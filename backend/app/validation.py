"""Общий валидатор плана: используется при утверждении и в экспериментах. Без базы."""

from collections import Counter
from datetime import datetime

from app.models import SOURCE_BATCH, SOURCE_PURCHASE, Batch, Household, Offer, PlanLine
from app.rules import batch_reasons, product_reasons


def check_plan(
    lines: list[PlanLine],
    batches: dict[str, Batch],
    households: dict[str, Household],
    offers: dict[str, Offer],
    covered: dict[tuple[str, str], int],
    handover_at: datetime,
    purchase_total_kopecks: int,
    budget_left_kopecks: int,
) -> list[dict]:
    found: list[dict] = []
    used: Counter = Counter()
    adding: Counter = Counter()
    purchases = 0

    for line in lines:
        where = {"batch_id": line.batch_id, "household_id": line.household_id}
        if type(line.packs) is not int or line.packs <= 0:
            found.append({"code": "invalid_quantity", **where})
            continue
        household = households[line.household_id]
        adding[(line.household_id, line.category)] += line.packs
        if line.source == SOURCE_BATCH:
            batch = batches.get(line.batch_id)
            if batch is None:
                found.append({"code": "batch_unavailable", **where})
                continue
            used[batch.id] += line.packs
            sku, allergens = batch.sku, batch.allergens
            reasons = batch_reasons(batch, handover_at)
            if line.sku_id != batch.sku_id:
                reasons.append("sku_mismatch")
        elif line.source == SOURCE_PURCHASE:
            offer = offers.get(line.sku_id)
            if offer is None:
                found.append({"code": "offer_unavailable", "sku_id": line.sku_id})
                continue
            if offer.price_kopecks != line.unit_price_kopecks:
                found.append({"code": "price_changed", "sku_id": line.sku_id})
            sku, allergens = offer.sku, offer.allergens
            reasons = []
            purchases += line.packs * line.unit_price_kopecks
        else:
            found.append({"code": "unknown_source", **where})
            continue
        reasons += product_reasons(sku, allergens, household)
        if sku.category != line.category:
            reasons.append("category_mismatch")
        found += [{"code": reason, **where} for reason in sorted(set(reasons))]

    for batch_id, packs in used.items():
        if packs > batches[batch_id].available_packs:
            found.append({"code": "insufficient_stock", "batch_id": batch_id})
    for (hid, category), packs in adding.items():
        required = {n.category: n.required_packs for n in households[hid].needs}.get(category, 0)
        if covered.get((hid, category), 0) + packs > required:
            found.append({"code": "need_exceeded", "household_id": hid, "category": category})
    if purchases != purchase_total_kopecks:
        found.append({"code": "total_mismatch"})
    if purchases > budget_left_kopecks:
        found.append({"code": "budget_exceeded"})
    return found
