"""Жёсткие ограничения. Один набор правил для расчёта, утверждения и показа семье."""

from datetime import datetime

from app.models import BATCH_CONFIRMED, Batch, Household, Offer, Sku


def batch_reasons(batch: Batch, handover_at: datetime) -> list[str]:
    """Причины, по которым партию нельзя выдать никому."""
    reasons = []
    if batch.status != BATCH_CONFIRMED:
        reasons.append("not_confirmed")
    if batch.expires_at <= handover_at:
        reasons.append("expired_by_handover")
    if batch.allergens is None:
        reasons.append("allergens_unknown")
    return reasons


def product_reasons(sku: Sku, allergens: list[str] | None, household: Household) -> list[str]:
    """Причины, по которым товар не подходит конкретной семье."""
    reasons = []
    if allergens is None:
        reasons.append("allergens_unknown")
    elif set(allergens) & set(household.allergies):
        reasons.append("allergen_conflict")
    if sku.storage == "chilled" and not household.has_fridge:
        reasons.append("no_fridge")
    elif sku.storage == "frozen" and not household.has_freezer:
        reasons.append("no_freezer")
    elif sku.storage not in ("ambient", "chilled", "frozen"):
        reasons.append("storage_unknown")
    return reasons


def safe_offers(offers: list[Offer], category: str, household: Household) -> list[Offer]:
    """Допустимые покупки, от дешёвой к дорогой с фиксированным tie-breaker."""
    return sorted(
        (
            o
            for o in offers
            if o.sku.category == category and not product_reasons(o.sku, o.allergens, household)
        ),
        key=lambda o: (o.price_kopecks, o.sku_id),
    )
