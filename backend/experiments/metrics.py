from collections import Counter
from datetime import timedelta
from fractions import Fraction

from app.models import SOURCE_BATCH, SOURCE_PURCHASE, PlanLine
from app.rules import batch_reasons, product_reasons, safe_offers
from app.validation import check_plan
from experiments.scenarios import World


def validate(world: World, lines: list[PlanLine]) -> list[dict]:
    total = sum(l.packs * l.unit_price_kopecks for l in lines if l.source == SOURCE_PURCHASE)
    return check_plan(
        lines,
        batches={b.id: b for b in world.batches},
        households={h.id: h for h in world.households},
        offers={o.sku_id: o for o in world.offers},
        covered={},
        handover_at=world.handover_at,
        purchase_total_kopecks=total,
        budget_left_kopecks=world.budget_kopecks,
    )


def evaluate(world: World, lines: list[PlanLine], near_expiry_hours: int) -> dict:
    got: Counter = Counter()
    used: Counter = Counter()
    for line in lines:
        got[(line.household_id, line.category)] += line.packs
        if line.source == SOURCE_BATCH:
            used[line.batch_id] += line.packs
    coverage = []
    missing = {"unaffordable_or_unallocated": 0, "no_safe_offer": 0}
    for h in world.households:
        shares = []
        for need in h.needs:
            have = min(got[(h.id, need.category)], need.required_packs)
            shares.append(Fraction(have, need.required_packs))
            key = "unaffordable_or_unallocated" if safe_offers(world.offers, need.category, h) else "no_safe_offer"
            missing[key] += need.required_packs - have
        coverage.append(sum(shares) / len(shares))
    ordered = sorted(coverage)
    usable = [b for b in world.batches if not batch_reasons(b, world.handover_at)]
    limit = world.handover_at + timedelta(hours=near_expiry_hours)
    spent = sum(l.packs * l.unit_price_kopecks for l in lines if l.source == SOURCE_PURCHASE)
    # Остаток партии, который ещё мог бы закрыть чью-то потребность: признак упущенной выдачи.
    stranded = sum(
        1 for b in usable if b.available_packs > used[b.id] and any(
            need.category == b.sku.category and got[(h.id, need.category)] < need.required_packs
            and not product_reasons(b.sku, b.allergens, h)
            for h in world.households for need in h.needs
        )
    )
    return {
        "households": len(world.households),
        "coverage_mean": round(float(sum(coverage) / len(coverage)), 6),
        "coverage_min": round(float(ordered[0]), 6),
        "coverage_p25": round(float(ordered[(len(ordered) - 1) // 4]), 6),
        "deficit_packs": sum(missing.values()),
        "deficit_unaffordable_or_unallocated": missing["unaffordable_or_unallocated"],
        "deficit_no_safe_offer": missing["no_safe_offer"],
        "budget_kopecks": world.budget_kopecks,
        "spent_kopecks": spent,
        "unspent_kopecks": world.budget_kopecks - spent,
        "batch_packs_usable": sum(b.available_packs for b in usable),
        "batch_packs_given": sum(used.values()),
        "near_expiry_packs_left": sum(b.available_packs - used[b.id] for b in usable if b.expires_at <= limit),
        "batches_with_unused_usable_demand": stranded,
        "violations": len(validate(world, lines)),
    }
