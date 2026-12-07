"""Четыре стратегии на одинаковых входах и с одинаковыми жёсткими ограничениями.

Общее для всех: пригодность — app.rules; сначала подтверждённые партии, затем закупки
из общего бюджета; для категории и семьи покупается самый дешёвый допустимый товар
(равенство цены — по sku_id); одна упаковка за шаг; остаточной потребности не превышать.

even   — равномерная: круги по семьям в порядке id, за круг не более одной упаковки;
         категория — первая по алфавиту доступная; партия — с меньшим id.
greedy — по приросту покрытия: партии — пара (семья, категория) с наибольшим приростом
         покрытия семьи 1/(число категорий × потребность); закупки — наибольший прирост
         на копейку; равенства — id семьи, категория; партия — с меньшим id.
fefo   — партии по сроку (равенство — id), каждая упаковка первой подходящей семье по id;
         закупки: семьи по id, их категории по алфавиту, пока хватает бюджета.
current — действующая эвристика app.allocation.build_plan: семья с наименьшим покрытием,
         среди партий FEFO, затем закупки в том же порядке приоритета.
"""

from collections import Counter
from fractions import Fraction

from app.allocation import build_plan
from app.models import SOURCE_BATCH, SOURCE_PURCHASE, PlanLine
from app.rules import batch_reasons, product_reasons, safe_offers
from experiments.scenarios import World


class State:
    def __init__(self, world: World):
        self.households = {h.id: h for h in sorted(world.households, key=lambda h: h.id)}
        self.required = {(h.id, n.category): n.required_packs for h in self.households.values() for n in h.needs}
        self.categories = Counter(h for h, _ in self.required)
        self.covered: Counter = Counter()
        self.batches = sorted(
            (b for b in world.batches if not batch_reasons(b, world.handover_at)), key=lambda b: b.id
        )
        self.stock = {b.id: b.available_packs for b in self.batches}
        self.offers = world.offers
        self.budget = world.budget_kopecks
        self.packs: Counter = Counter()

    def open_keys(self) -> list[tuple[str, str]]:
        return sorted(k for k in self.required if self.covered[k] < self.required[k])

    def batch_for(self, key, order=None):
        hid, category = key
        for b in order or self.batches:
            if self.stock[b.id] > 0 and b.sku.category == category and not product_reasons(
                b.sku, b.allergens, self.households[hid]
            ):
                return b
        return None

    def offer_for(self, key):
        options = safe_offers(self.offers, key[1], self.households[key[0]])
        return options[0] if options and options[0].price_kopecks <= self.budget else None

    def give_batch(self, key, batch):
        self.stock[batch.id] -= 1
        self._add(key, batch.sku_id, SOURCE_BATCH, batch.id, 0)

    def buy(self, key, offer):
        self.budget -= offer.price_kopecks
        self._add(key, offer.sku_id, SOURCE_PURCHASE, None, offer.price_kopecks)

    def _add(self, key, sku_id, source, batch_id, price):
        self.covered[key] += 1
        self.packs[(*key, sku_id, source, batch_id, price)] += 1

    def lines(self) -> list[PlanLine]:
        return [
            PlanLine(household_id=h, category=c, sku_id=s, source=src, batch_id=b, unit_price_kopecks=p, packs=n)
            for (h, c, s, src, b, p), n in sorted(self.packs.items(), key=lambda i: tuple(map(str, i[0])))
        ]


def _round_robin(state: State, find, give):
    progressed = True
    while progressed:
        progressed = False
        for hid in state.households:
            for key in (k for k in state.open_keys() if k[0] == hid):
                found = find(key)
                if found is not None:
                    give(key, found)
                    progressed = True
                    break


def even(world: World) -> list[PlanLine]:
    s = State(world)
    _round_robin(s, s.batch_for, s.give_batch)
    _round_robin(s, s.offer_for, s.buy)
    return s.lines()


def greedy(world: World) -> list[PlanLine]:
    s = State(world)

    def gain(key):
        return Fraction(1, s.categories[key[0]] * s.required[key])

    for find, give, score in (
        (s.batch_for, s.give_batch, lambda key, _: gain(key)),
        (s.offer_for, s.buy, lambda key, offer: gain(key) / offer.price_kopecks),
    ):
        while True:
            options = [(key, found) for key in s.open_keys() if (found := find(key)) is not None]
            if not options:
                break
            give(*min(options, key=lambda o: (-score(*o), o[0])))
    return s.lines()


def fefo(world: World) -> list[PlanLine]:
    s = State(world)
    for batch in sorted(s.batches, key=lambda b: (b.expires_at, b.id)):
        while s.stock[batch.id]:
            key = next((k for k in s.open_keys() if s.batch_for(k, [batch])), None)
            if key is None:
                break
            s.give_batch(key, batch)
    for key in s.open_keys():
        while s.covered[key] < s.required[key] and (offer := s.offer_for(key)):
            s.buy(key, offer)
    return s.lines()


def current(world: World) -> list[PlanLine]:
    draft = build_plan(world.households, world.batches, world.offers, {}, world.budget_kopecks, world.handover_at)
    return [PlanLine(**line) for line in draft.lines]


STRATEGIES = {"even": even, "greedy": greedy, "fefo": fefo, "current": current}
