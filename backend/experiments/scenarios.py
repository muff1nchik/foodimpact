"""Синтетические входы распределения. Один seed даёт общий базовый мир для всех
сценариев и стратегий; сценарий меняет только описанные в конфиге параметры."""

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from app.models import BATCH_CONFIRMED, BATCH_UNCONFIRMED, Batch, Household, Need, Offer, Sku
from app.seed import OFFERS, SKUS

ALLERGENS = {sku: allergens for sku, _, allergens in OFFERS}
CATEGORIES = sorted({category for _, _, category, _ in SKUS})


@dataclass
class World:
    households: list[Household]
    batches: list[Batch]
    offers: list[Offer]
    budget_kopecks: int
    handover_at: datetime

    def to_dict(self) -> dict:
        return {
            "budget_kopecks": self.budget_kopecks,
            "handover_at": self.handover_at.isoformat(),
            "households": [
                dict(id=h.id, allergies=h.allergies, has_fridge=h.has_fridge, has_freezer=h.has_freezer,
                     needs={n.category: n.required_packs for n in h.needs})
                for h in self.households
            ],
            "batches": [
                dict(id=b.id, sku_id=b.sku_id, status=b.status, available_packs=b.available_packs,
                     expires_at=b.expires_at.isoformat(), allergens=b.allergens)
                for b in self.batches
            ],
            "offers": [
                dict(sku_id=o.sku_id, price_kopecks=o.price_kopecks, allergens=o.allergens)
                for o in self.offers
            ],
        }


def household(seed: int, index: int) -> Household:
    rng = random.Random(f"household:{seed}:{index}")
    allergies = [a for a, p in (("milk", 0.2), ("gluten", 0.15)) if rng.random() < p]
    needs = {c: rng.randint(0, 4) for c in CATEGORIES}
    if not any(needs.values()):
        needs[rng.choice(CATEGORIES)] = 1
    return Household(
        id=f"h{index:03d}", label=f"h{index:03d}", allergies=allergies,
        has_fridge=rng.random() < 0.75, has_freezer=rng.random() < 0.3,
        needs=[Need(category=c, required_packs=n) for c, n in needs.items() if n],
    )


def build_world(config: dict, scenario: dict, seed: int) -> World:
    handover = datetime.fromisoformat(config["handover_at"])
    skus = {i: Sku(id=i, name=n, category=c, storage=s) for i, n, c, s in SKUS}
    prices = random.Random(f"prices:{seed}")
    offers = [
        Offer(sku_id=i, sku=skus[i], price_kopecks=price * prices.randint(85, 115) // 100, allergens=a)
        for i, price, a in OFFERS
    ]
    batches = []
    for index in range(config["batches"]):
        rng = random.Random(f"batch:{seed}:{index}")
        sku_id = rng.choice(sorted(skus))
        packs = rng.randint(1, 10)
        hours = rng.randint(-12, 200)  # относительно передачи; <= 0 означает негодность
        status = BATCH_CONFIRMED if rng.random() >= 0.15 else BATCH_UNCONFIRMED
        allergens = None if rng.random() < 0.1 else ALLERGENS[sku_id]
        if scenario.get("force_near_expiry") and hours > 0:
            hours = 1 + hours % config["near_expiry_hours"]
        packs *= scenario.get("batch_pack_multiplier", 1)
        batches.append(
            Batch(id=f"b{index:03d}", store_id="synthetic", sku_id=sku_id, sku=skus[sku_id],
                  on_hand_packs=packs, available_packs=packs if status == BATCH_CONFIRMED else 0,
                  status=status, allergens=allergens, expires_at=handover + timedelta(hours=hours))
        )
    count = config["households"] + scenario.get("extra_households", 0)
    # Бюджет привязан к базовому числу семей: рост числа семей не добавляет денег.
    base = config["households"] * config["budget_kopecks_per_base_household"]
    return World(
        households=[household(seed, i) for i in range(count)],
        batches=batches,
        offers=offers,
        budget_kopecks=base * scenario.get("budget_percent", 100) // 100,
        handover_at=handover,
    )
