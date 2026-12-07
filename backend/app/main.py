from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import config, guest, services
from app.db import get_session
from app.distribution import compare, summarize
from app.experiment import load_comparison
from app.forecast import SeasonalNaive, potential_surplus
from app.models import (
    PLAN_APPROVED,
    Batch,
    Budget,
    DemoUser,
    Household,
    Offer,
    PickupPoint,
    Plan,
    Sale,
    Sku,
    Store,
)
from app.rules import safe_offers
from app.schemas import (
    ApproveOut,
    BatchOut,
    BudgetIn,
    BudgetOut,
    ConfirmIn,
    DemoAccountsOut,
    ExperimentOut,
    HouseholdSetOut,
    LineOut,
    PlanIn,
    PlanOut,
    ReferenceOut,
    SurplusOut,
)

app = FastAPI(title="FoodImpact AI — демо на синтетических данных", version="0.1.0")

# Завершение транзакции гостя до отправки ответа позволяет сразу читать результат операции.
data_session = Depends(guest.request_session, scope="function")
app.post("/demo/session", status_code=204)(guest.open_session)


@app.exception_handler(services.DomainError)
def domain_error(_: Request, error: services.DomainError):
    return JSONResponse(
        status_code=error.status, content={"error": error.code, "details": error.details}
    )


def require(role: str):
    """Демо-роли по статическим токенам из seed. Это не промышленная аутентификация."""

    def dependency(
        x_demo_token: str = Header(default=""), session: Session = data_session
    ) -> DemoUser:
        user = session.get(DemoUser, x_demo_token)
        if user is None:
            raise HTTPException(401, "unknown_token")
        if user.role != role:
            raise HTTPException(403, "wrong_role")
        return user

    return dependency


def batch_out(b: Batch) -> dict:
    return dict(
        id=b.id,
        sku_id=b.sku_id,
        sku_name=b.sku.name,
        category=b.sku.category,
        storage=b.sku.storage,
        status=b.status,
        on_hand_packs=b.on_hand_packs,
        available_packs=b.available_packs,
        expires_at=b.expires_at,
        allergens=b.allergens,
    )


def budget_out(b: Budget) -> BudgetOut:
    return BudgetOut(
        total_kopecks=b.total_kopecks,
        spent_kopecks=b.spent_kopecks,
        remaining_kopecks=b.total_kopecks - b.spent_kopecks,
    )


def plan_context(s: Session) -> dict:
    """Справочники для сводки по пунктам; один раз на запрос, даже для списка планов."""
    return dict(
        households=list(s.scalars(select(Household).order_by(Household.id))),
        points=list(s.scalars(select(PickupPoint).order_by(PickupPoint.id))),
        batch_store=dict(s.execute(select(Batch.id, Batch.store_id)).all()),
        store_names=dict(s.execute(select(Store.id, Store.name)).all()),
    )


def replaced_by(s: Session) -> dict[int, tuple[int, bool]]:
    """Черновик → (план, который его заменил; были ли причины)."""
    rows = s.execute(select(Plan.id, Plan.replaces_plan_id, Plan.replace_reasons).where(Plan.replaces_plan_id.is_not(None)))
    return {old: (new, bool(reasons)) for new, old, reasons in rows}


def plan_out(plan: Plan, s: Session, context: dict | None = None, replaced: dict | None = None) -> PlanOut:
    # Сводка строится из строк и дефицитов этого же объекта плана в том же ответе.
    context = context or plan_context(s)
    replaced = replaced if replaced is not None else replaced_by(s)
    fields = ("id", "status", "handover_at", "approved_at", "purchase_total_kopecks", "deficits", "exclusions",
              "replaces_plan_id")
    successor, had_reasons = replaced.get(plan.id, (None, False))
    previous = s.get(Plan, plan.replaces_plan_id) if plan.replaces_plan_id else None
    return PlanOut.model_validate(
        {k: getattr(plan, k) for k in fields}
        | {
            "lines": [LineOut.model_validate(l, from_attributes=True) for l in plan.lines],
            "distribution": summarize(plan, **context),
            "replaced_by_plan_id": successor,
            "stale": plan.status != PLAN_APPROVED and had_reasons,
            "comparison": compare(previous, plan, **context) if previous else None,
        }
    )


@app.get("/health")
def health(session: Session = Depends(get_session)):
    session.execute(select(Budget.id))
    return {"status": "ok", "data_origin": "synthetic_demo", "demo_now": config.now().isoformat()}


@app.get("/demo/accounts", response_model=DemoAccountsOut)
def demo_accounts(s: Session = data_session):
    """Списки для переключателей магазина и семьи берутся из данных, а не из кода интерфейса."""
    stores = s.execute(
        select(Store.id, Store.name, DemoUser.token)
        .join(DemoUser, DemoUser.store_id == Store.id)
        .where(DemoUser.role == "store")
        .order_by(Store.id, DemoUser.token)
    ).all()
    households = s.execute(
        select(Household.id, Household.label, DemoUser.token)
        .join(DemoUser, DemoUser.household_id == Household.id)
        .where(DemoUser.role == "household")
        .order_by(Household.id, DemoUser.token)
    ).all()
    return DemoAccountsOut(
        stores=[dict(id=i, name=n, token=t) for i, n, t in stores],
        households=[dict(id=i, label=n, token=t) for i, n, t in households],
    )


@app.get("/store/batches", response_model=list[SurplusOut])
def store_batches(user: DemoUser = Depends(require("store")), s: Session = data_session):
    model = SeasonalNaive()
    now = config.now()
    as_of = now.date()
    batches = list(s.scalars(select(Batch).where(Batch.store_id == user.store_id).order_by(Batch.id)))
    signals: dict = {}
    for sku_id in {b.sku_id for b in batches}:
        history = {
            row.day: row.packs
            for row in s.scalars(
                select(Sale).where(
                    Sale.store_id == user.store_id, Sale.sku_id == sku_id, Sale.day < as_of
                )
            )
        }
        group = [(b.id, b.on_hand_packs, b.expires_at) for b in batches if b.sku_id == sku_id]
        signals |= potential_surplus(group, history, now, model)
    return [
        batch_out(b) | signals[b.id] | {"forecast_model": model.name, "forecast_as_of": as_of}
        for b in batches
    ]


@app.post("/store/batches/{batch_id}/confirm", response_model=BatchOut)
def confirm(
    batch_id: str,
    body: ConfirmIn,
    user: DemoUser = Depends(require("store")),
    s: Session = data_session,
):
    if not body.condition_checked:
        raise services.DomainError(422, "condition_not_checked")
    return batch_out(services.confirm_batch(s, user.store_id, batch_id, body.packs))


@app.post("/store/batches/{batch_id}/withdraw", response_model=BatchOut)
def withdraw(
    batch_id: str, user: DemoUser = Depends(require("store")), s: Session = data_session
):
    return batch_out(services.withdraw_batch(s, user.store_id, batch_id))


@app.get("/fund/budget", response_model=BudgetOut, dependencies=[Depends(require("fund"))])
def get_budget(s: Session = data_session):
    return budget_out(s.get(Budget, 1))


@app.put("/fund/budget", response_model=BudgetOut, dependencies=[Depends(require("fund"))])
def put_budget(body: BudgetIn, s: Session = data_session):
    return budget_out(services.set_budget(s, body.total_kopecks))


@app.post(
    "/fund/plans", response_model=PlanOut, status_code=201, dependencies=[Depends(require("fund"))]
)
def create_plan(body: PlanIn, s: Session = data_session):
    return plan_out(services.create_plan(s, body.handover_at), s)


@app.get("/fund/plans", response_model=list[PlanOut], dependencies=[Depends(require("fund"))])
def list_plans(s: Session = data_session):
    """Сначала новые. Нужен интерфейсу, чтобы восстановить состояние после обновления."""
    context, replaced = plan_context(s), replaced_by(s)
    return [plan_out(p, s, context, replaced) for p in s.scalars(select(Plan).order_by(Plan.id.desc()))]


@app.get("/fund/reference", response_model=ReferenceOut, dependencies=[Depends(require("fund"))])
def reference(s: Session = data_session):
    households = list(s.scalars(select(Household)))
    batches = list(s.scalars(select(Batch)))
    return ReferenceOut(
        households={h.id: h.label for h in households},
        skus={k.id: k.name for k in s.scalars(select(Sku))},
        batches={b.id: b.sku.name for b in batches},
        stores={x.id: x.name for x in s.scalars(select(Store))},
        batch_stores={b.id: b.store_id for b in batches},
        batch_transport={b.id: dict(expires_at=b.expires_at, storage=b.sku.storage) for b in batches},
        pickup_points={p.id: p.name for p in s.scalars(select(PickupPoint))},
        household_points={h.id: h.pickup_point_id for h in households},
    )


@app.get("/fund/experiment", response_model=ExperimentOut, dependencies=[Depends(require("fund"))])
def experiment():
    """Сохранённые синтетические прогоны. К текущим планам и бюджету не относятся."""
    data = load_comparison()
    if data is None:
        raise services.DomainError(404, "experiment_unavailable")
    return data


@app.get("/fund/plans/{plan_id}", response_model=PlanOut, dependencies=[Depends(require("fund"))])
def get_plan(plan_id: int, s: Session = data_session):
    plan = s.get(Plan, plan_id)
    if plan is None:
        raise services.DomainError(404, "plan_not_found")
    return plan_out(plan, s)


@app.post(
    "/fund/plans/{plan_id}/approve",
    response_model=ApproveOut,
    dependencies=[Depends(require("fund"))],
)
def approve(plan_id: int, s: Session = data_session):
    plan, already = services.approve_plan(s, plan_id)
    return ApproveOut(already_approved=already, plan=plan_out(plan, s), budget=budget_out(s.get(Budget, 1)))


@app.get("/household/set", response_model=HouseholdSetOut)
def household_set(
    user: DemoUser = Depends(require("household")), s: Session = data_session
):
    household = s.get(Household, user.household_id)
    plans = list(s.scalars(select(Plan).where(Plan.status == PLAN_APPROVED).order_by(Plan.id)))
    skus = {k.id: k for k in s.scalars(select(Sku))}
    batches = {b.id: b for b in s.scalars(select(Batch))}
    offers = list(s.scalars(select(Offer)))
    covered = services.covered_needs(s)

    items = [
        dict(
            plan_id=p.id,
            handover_at=p.handover_at,
            sku_id=line.sku_id,
            sku_name=skus[line.sku_id].name,
            category=line.category,
            source=line.source,
            batch_id=line.batch_id,
            packs=line.packs,
        )
        for p in plans
        for line in p.lines
        if line.household_id == household.id
    ]
    # Причины дефицита и исключений — из последнего утверждённого плана.
    latest = max(plans, key=lambda p: (p.approved_at, p.id), default=None)
    reasons = {
        d["category"]: d["reason"]
        for d in (latest.deficits if latest else [])
        if d["household_id"] == household.id
    }
    excluded = [
        dict(
            plan_id=latest.id,
            batch_id=e["batch_id"],
            sku_name=batches[e["batch_id"]].sku.name,
            category=batches[e["batch_id"]].sku.category,
            reasons=e["reasons"],
        )
        for e in (latest.exclusions if latest else [])
        # Неподтверждённые партии семье не показываем: это ещё не наличие.
        if e["household_id"] in (None, household.id)
        and "not_confirmed" not in e["reasons"]
        and batches[e["batch_id"]].sku.category in {n.category for n in household.needs}
    ]
    needs = []
    for need in household.needs:
        got = covered.get((household.id, need.category), 0)
        missing = need.required_packs - got
        needs.append(
            dict(
                category=need.category,
                required_packs=need.required_packs,
                covered_packs=got,
                missing_packs=missing,
                reason=(reasons.get(need.category) or "not_planned_yet") if missing else None,
                purchase_options=[
                    dict(sku_id=o.sku_id, name=o.sku.name, price_kopecks=o.price_kopecks)
                    for o in safe_offers(offers, need.category, household)
                ]
                if missing
                else [],
            )
        )
    point = s.get(PickupPoint, household.pickup_point_id) if household.pickup_point_id else None
    return HouseholdSetOut(
        household_id=household.id,
        label=household.label,
        pickup_point=dict(id=point.id, name=point.name) if point else None,
        items=items,
        needs=needs,
        excluded=excluded,
    )
