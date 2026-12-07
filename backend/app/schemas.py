from datetime import date, datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConfirmIn(Strict):
    packs: StrictInt = Field(gt=0, le=1_000_000)
    condition_checked: bool = Field(description="Сотрудник проверил пригодность партии")


class BudgetIn(Strict):
    total_kopecks: StrictInt = Field(ge=0, le=10**12)


class PlanIn(Strict):
    handover_at: AwareDatetime


class BatchOut(BaseModel):
    id: str
    sku_id: str
    sku_name: str
    category: str
    storage: str
    status: str
    on_hand_packs: int
    available_packs: int
    expires_at: datetime
    allergens: list[str] | None


class SurplusOut(BatchOut):
    forecast_model: str
    forecast_as_of: date
    expired: bool
    intraday_demand_unknown: bool
    insufficient_history: bool
    expected_sales_packs: int | None
    potential_surplus_packs: int | None


class BudgetOut(BaseModel):
    total_kopecks: int
    spent_kopecks: int
    remaining_kopecks: int


class BatchTransportOut(BaseModel):
    expires_at: datetime
    storage: str


class ReferenceOut(BaseModel):
    households: dict[str, str]
    skus: dict[str, str]
    batches: dict[str, str]
    stores: dict[str, str]
    batch_stores: dict[str, str]
    batch_transport: dict[str, BatchTransportOut]
    pickup_points: dict[str, str]
    household_points: dict[str, str | None]


class DemoStoreOut(BaseModel):
    id: str
    name: str
    token: str


class DemoHouseholdOut(BaseModel):
    id: str
    label: str
    token: str


class DemoAccountsOut(BaseModel):
    """Демо-входы. Токены статические и уже известны интерфейсу: это не аутентификация."""

    stores: list[DemoStoreOut]
    households: list[DemoHouseholdOut]


class PickupPointOut(BaseModel):
    id: str
    name: str


class StrategyResultOut(BaseModel):
    id: str
    runs: int
    coverage_mean: float
    coverage_min_mean: float
    spent_kopecks_mean: int
    violations: int


class ScenarioResultOut(BaseModel):
    id: str
    budget_kopecks: int
    strategies: list[StrategyResultOut]


class ExperimentOut(BaseModel):
    name: str
    data_origin: str
    seeds: int
    scenarios: list[ScenarioResultOut]
    not_applicable: dict[str, str]


class LineOut(BaseModel):
    household_id: str
    category: str
    sku_id: str
    source: str
    batch_id: str | None
    packs: int
    unit_price_kopecks: int


class DeficitOut(BaseModel):
    household_id: str
    category: str
    missing_packs: int
    reason: str


class ExclusionOut(BaseModel):
    batch_id: str
    household_id: str | None
    reasons: list[str]


class SourceOut(BaseModel):
    store_id: str
    store_name: str
    packs: int


class PointDeficitOut(BaseModel):
    category: str
    missing_packs: int


class PointSummaryOut(BaseModel):
    pickup_point_id: str | None  # None — «Пункт не назначен»
    name: str | None
    households_total: int
    households_helped: int
    store_packs: int
    purchase_packs: int
    sources: list[SourceOut]
    deficits: list[PointDeficitOut]
    missing_packs: int


class DistributionTotalsOut(BaseModel):
    store_packs: int
    purchase_packs: int
    households_helped: int
    missing_packs: int


class DistributionOut(BaseModel):
    plan_id: int
    status: str
    points: list[PointSummaryOut]
    totals: DistributionTotalsOut


class FiguresOut(BaseModel):
    store_packs: int
    purchase_packs: int
    purchase_kopecks: int
    missing_packs: int


class TotalFiguresOut(FiguresOut):
    households_helped: int


class CategoryChangeOut(BaseModel):
    category: str
    before: int
    after: int


class PointChangeOut(BaseModel):
    pickup_point_id: str | None
    name: str | None
    before: FiguresOut
    after: FiguresOut
    deficits: list[CategoryChangeOut]


class ReplaceReasonOut(BaseModel):
    code: str
    batch_id: str | None
    sku_id: str | None
    category: str | None
    store_id: str | None
    store_name: str | None
    households: list[str]


class ReplacementSourceOut(BaseModel):
    source: str
    sku_id: str
    batch_id: str | None
    store_id: str | None
    store_name: str | None
    packs: int
    kopecks: int


class ReplacementOut(BaseModel):
    household_id: str
    pickup_point_id: str | None
    category: str
    direct: bool  # задето причиной пересчёта; иначе — косвенное перераспределение
    removed: list[ReplacementSourceOut]
    added: list[ReplacementSourceOut]
    missing_before: int
    missing_after: int


class ComparisonTotalsOut(BaseModel):
    before: TotalFiguresOut
    after: TotalFiguresOut


class ComparisonOut(BaseModel):
    previous_plan_id: int
    plan_id: int
    previous_stale: bool
    reasons: list[ReplaceReasonOut]
    totals: ComparisonTotalsOut
    points: list[PointChangeOut]
    replacements: list[ReplacementOut]


class PlanOut(BaseModel):
    id: int
    status: str
    method: str = "greedy_fefo_then_cheapest_purchase"
    handover_at: datetime
    approved_at: datetime | None
    purchase_total_kopecks: int
    lines: list[LineOut]
    deficits: list[DeficitOut]
    exclusions: list[ExclusionOut]
    distribution: DistributionOut
    # Связь пересчёта: этот план заменил черновик / этот черновик заменён и устарел.
    replaces_plan_id: int | None = None
    replaced_by_plan_id: int | None = None
    stale: bool = False
    comparison: ComparisonOut | None = None


class ApproveOut(BaseModel):
    already_approved: bool
    plan: PlanOut
    budget: BudgetOut


class SetItemOut(BaseModel):
    plan_id: int
    handover_at: datetime
    sku_id: str
    sku_name: str
    category: str
    source: str
    batch_id: str | None
    packs: int


class PurchaseOptionOut(BaseModel):
    sku_id: str
    name: str
    price_kopecks: int


class NeedOut(BaseModel):
    category: str
    required_packs: int
    covered_packs: int
    missing_packs: int
    reason: str | None
    purchase_options: list[PurchaseOptionOut]


class ExcludedForYouOut(BaseModel):
    plan_id: int
    batch_id: str
    sku_name: str
    category: str
    reasons: list[str]


class HouseholdSetOut(BaseModel):
    data_origin: str = "synthetic_demo"
    household_id: str
    label: str
    pickup_point: PickupPointOut | None
    items: list[SetItemOut]
    needs: list[NeedOut]
    excluded: list[ExcludedForYouOut]
