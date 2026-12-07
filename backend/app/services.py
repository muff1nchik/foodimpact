"""Операции над общим состоянием. Каждое изменение — одна транзакция."""

from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import config
from app.allocation import build_plan
from app.models import (
    BATCH_CONFIRMED,
    BATCH_UNCONFIRMED,
    PLAN_APPROVED,
    PLAN_DRAFT,
    SOURCE_BATCH,
    SOURCE_PURCHASE,
    Batch,
    Budget,
    Household,
    Offer,
    Plan,
    PlanLine,
)
from app.validation import check_plan


class DomainError(Exception):
    def __init__(self, status: int, code: str, details: list | None = None):
        super().__init__(code)
        self.status = status
        self.code = code
        self.details = details or []


def lock_budget(session: Session) -> Budget:
    return session.execute(select(Budget).where(Budget.id == 1).with_for_update()).scalar_one()


def covered_needs(session: Session) -> dict[tuple[str, str], int]:
    rows = session.execute(
        select(PlanLine.household_id, PlanLine.category, func.sum(PlanLine.packs))
        .join(Plan, Plan.id == PlanLine.plan_id)
        .where(Plan.status == PLAN_APPROVED)
        .group_by(PlanLine.household_id, PlanLine.category)
    )
    return {(h, c): int(n) for h, c, n in rows}


def own_batch(session: Session, store_id: str, batch_id: str) -> Batch:
    batch = session.execute(
        select(Batch).where(Batch.id == batch_id).with_for_update(of=Batch)
    ).scalar_one_or_none()
    # Чужая партия неотличима от отсутствующей.
    if batch is None or batch.store_id != store_id:
        raise DomainError(404, "batch_not_found")
    return batch


def confirm_batch(session: Session, store_id: str, batch_id: str, packs: int) -> Batch:
    batch = own_batch(session, store_id, batch_id)
    if batch.status == BATCH_CONFIRMED:
        # Повтор того же подтверждения безопасен и остаток не восстанавливает.
        raise DomainError(409, "already_confirmed")
    if batch.expires_at <= config.now():
        raise DomainError(422, "batch_expired")
    if packs > batch.on_hand_packs:
        raise DomainError(422, "exceeds_on_hand")
    batch.status = BATCH_CONFIRMED
    batch.available_packs = packs
    batch.confirmed_at = config.now()
    session.commit()
    return batch


def withdraw_batch(session: Session, store_id: str, batch_id: str) -> Batch:
    batch = own_batch(session, store_id, batch_id)
    batch.status = BATCH_UNCONFIRMED
    batch.available_packs = 0
    batch.confirmed_at = None
    session.commit()
    return batch


def set_budget(session: Session, total_kopecks: int) -> Budget:
    budget = lock_budget(session)
    if total_kopecks < budget.spent_kopecks:
        raise DomainError(409, "below_spent")
    budget.total_kopecks = total_kopecks
    session.commit()
    return budget


def create_plan(session: Session, handover_at: datetime) -> Plan:
    if handover_at <= config.now():
        raise DomainError(422, "handover_in_past")
    budget = lock_budget(session)  # согласованный снимок относительно утверждений
    # Пересчёт заменяет последний черновик; причина — то, чем он не прошёл бы утверждение сейчас.
    previous = session.scalars(select(Plan).order_by(Plan.id.desc()).limit(1)).first()
    replaces = previous if previous is not None and previous.status == PLAN_DRAFT else None
    draft = build_plan(
        households=list(session.scalars(select(Household))),
        batches=list(session.scalars(select(Batch))),
        offers=list(session.scalars(select(Offer))),
        already_covered=covered_needs(session),
        budget_left_kopecks=budget.total_kopecks - budget.spent_kopecks,
        handover_at=handover_at,
    )
    plan = Plan(
        handover_at=handover_at,
        created_at=config.now(),
        purchase_total_kopecks=draft.purchase_total_kopecks,
        exclusions=draft.exclusions,
        deficits=draft.deficits,
        lines=[PlanLine(**line) for line in draft.lines],
        replaces_plan_id=replaces.id if replaces else None,
        replace_reasons=stale_reasons(session, replaces, budget) if replaces else None,
    )
    session.add(plan)
    session.commit()
    return plan


def violations(session: Session, plan: Plan, budget: Budget) -> list[dict]:
    """Проверка плана по текущему состоянию. Блокирует используемые партии."""
    batch_ids = sorted({l.batch_id for l in plan.lines if l.batch_id})
    batches = {
        b.id: b
        for b in session.scalars(
            select(Batch).where(Batch.id.in_(batch_ids)).order_by(Batch.id).with_for_update(of=Batch)
        )
    }
    return check_plan(
        plan.lines,
        batches=batches,
        households={h.id: h for h in session.scalars(select(Household))},
        offers={o.sku_id: o for o in session.scalars(select(Offer))},
        covered=covered_needs(session),
        handover_at=plan.handover_at,
        purchase_total_kopecks=plan.purchase_total_kopecks,
        budget_left_kopecks=budget.total_kopecks - budget.spent_kopecks,
    )


def stale_reasons(session: Session, plan: Plan, budget: Budget) -> list[dict]:
    """Почему черновик нельзя утвердить по текущему состоянию; [] — можно. Ничего не меняет."""
    if plan.handover_at <= config.now():
        return [{"code": "handover_in_past"}]
    if not plan.lines:
        return [{"code": "plan_empty"}]
    return violations(session, plan, budget)


def approve_plan(session: Session, plan_id: int) -> tuple[Plan, bool]:
    """Возвращает (план, был_ли_утверждён_ранее). Всё или ничего."""
    budget = lock_budget(session)
    plan = session.get(Plan, plan_id)
    if plan is None:
        raise DomainError(404, "plan_not_found")
    if plan.status == PLAN_APPROVED:
        return plan, True
    # Черновик, заменённый пересчётом из-за нарушений, не утверждается, даже если нарушение
    # потом исчезло (магазин вернул партию): действующий — план, который его заменил.
    # Бюджет заблокирован выше, поэтому пересчёт не может вклиниться между проверкой и списанием.
    successor = session.execute(
        select(Plan.id, Plan.replace_reasons).where(Plan.replaces_plan_id == plan.id)
    ).first()
    if successor is not None and successor.replace_reasons:
        raise DomainError(409, "plan_stale", [{"code": "replaced_by_recalculation", "replaced_by_plan_id": successor.id}])
    if plan.handover_at <= config.now():
        raise DomainError(409, "plan_stale", [{"code": "handover_in_past"}])
    if not plan.lines:
        raise DomainError(409, "plan_empty")
    found = violations(session, plan, budget)
    if found:
        raise DomainError(409, "plan_stale", found)
    for line in plan.lines:
        if line.source == SOURCE_BATCH:
            batch = session.get(Batch, line.batch_id)
            batch.available_packs -= line.packs
            batch.on_hand_packs -= line.packs
        elif line.source == SOURCE_PURCHASE:
            budget.spent_kopecks += line.packs * line.unit_price_kopecks
    plan.status = PLAN_APPROVED
    plan.approved_at = config.now()
    session.commit()
    return plan, False
