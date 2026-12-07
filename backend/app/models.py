"""Общее состояние трёх ролей. Деньги — целые копейки, количество — целые упаковки.

Потребность измеряется в упаковках категории: все SKU одной категории
в демо-данных соизмеримы (одна упаковка закрывает одну единицу потребности).
"""

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

BATCH_UNCONFIRMED = "unconfirmed"
BATCH_CONFIRMED = "confirmed"
PLAN_DRAFT = "draft"
PLAN_APPROVED = "approved"
SOURCE_BATCH = "batch"
SOURCE_PURCHASE = "purchase"


class Base(DeclarativeBase):
    pass


class Store(Base):
    __tablename__ = "stores"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))


class PickupPoint(Base):
    """Условный пункт выдачи. В этом проходе только группирует результаты плана."""

    __tablename__ = "pickup_points"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))


class Sku(Base):
    __tablename__ = "skus"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(40))
    storage: Mapped[str] = mapped_column(String(10))  # ambient | chilled | frozen


class Batch(Base):
    __tablename__ = "batches"
    __table_args__ = (
        CheckConstraint("on_hand_packs >= 0"),
        CheckConstraint("available_packs >= 0 AND available_packs <= on_hand_packs"),
    )
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    store_id: Mapped[str] = mapped_column(ForeignKey("stores.id"))
    sku_id: Mapped[str] = mapped_column(ForeignKey("skus.id"))
    on_hand_packs: Mapped[int]
    available_packs: Mapped[int] = mapped_column(default=0)  # только подтверждённое
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(20), default=BATCH_UNCONFIRMED)
    # None — состав неизвестен; [] — аллергены проверены и отсутствуют.
    allergens: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    sku: Mapped[Sku] = relationship(lazy="joined")


class Sale(Base):
    __tablename__ = "sales"
    store_id: Mapped[str] = mapped_column(ForeignKey("stores.id"), primary_key=True)
    sku_id: Mapped[str] = mapped_column(ForeignKey("skus.id"), primary_key=True)
    day: Mapped[date] = mapped_column(primary_key=True)
    packs: Mapped[int]


class Offer(Base):
    """Каталог возможных закупок. Наличие в каталоге в этом проходе не ограничено."""

    __tablename__ = "offers"
    __table_args__ = (CheckConstraint("price_kopecks > 0"),)
    sku_id: Mapped[str] = mapped_column(ForeignKey("skus.id"), primary_key=True)
    price_kopecks: Mapped[int] = mapped_column(BigInteger)
    allergens: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    sku: Mapped[Sku] = relationship(lazy="joined")


class Household(Base):
    __tablename__ = "households"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    label: Mapped[str] = mapped_column(String(120))
    allergies: Mapped[list[str]] = mapped_column(JSON)
    has_fridge: Mapped[bool]
    has_freezer: Mapped[bool]
    # None — пункт ещё не назначен (например, у семей, созданных до появления пунктов).
    pickup_point_id: Mapped[str | None] = mapped_column(
        ForeignKey("pickup_points.id"), nullable=True, default=None
    )
    needs: Mapped[list["Need"]] = relationship(lazy="selectin", order_by="Need.category")


class Need(Base):
    __tablename__ = "needs"
    __table_args__ = (CheckConstraint("required_packs > 0"),)
    household_id: Mapped[str] = mapped_column(ForeignKey("households.id"), primary_key=True)
    category: Mapped[str] = mapped_column(String(40), primary_key=True)
    required_packs: Mapped[int]


class Budget(Base):
    """Единственная строка. Её блокировка сериализует утверждения планов."""

    __tablename__ = "budget"
    __table_args__ = (CheckConstraint("spent_kopecks >= 0 AND spent_kopecks <= total_kopecks"),)
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    total_kopecks: Mapped[int] = mapped_column(BigInteger)
    spent_kopecks: Mapped[int] = mapped_column(BigInteger, default=0)


class Plan(Base):
    __tablename__ = "plans"
    id: Mapped[int] = mapped_column(primary_key=True)
    status: Mapped[str] = mapped_column(String(20), default=PLAN_DRAFT)
    handover_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    purchase_total_kopecks: Mapped[int] = mapped_column(BigInteger)
    exclusions: Mapped[list[dict]] = mapped_column(JSON)
    deficits: Mapped[list[dict]] = mapped_column(JSON)
    # Черновик, который этот план заменил при пересчёте, и почему тот не прошёл бы проверку
    # утверждения в момент пересчёта ([] — старый черновик оставался выполнимым).
    replaces_plan_id: Mapped[int | None] = mapped_column(ForeignKey("plans.id"), nullable=True, default=None)
    replace_reasons: Mapped[list[dict] | None] = mapped_column(JSON(none_as_null=True), nullable=True, default=None)
    lines: Mapped[list["PlanLine"]] = relationship(
        lazy="selectin", order_by="PlanLine.id", cascade="all, delete-orphan"
    )


class PlanLine(Base):
    __tablename__ = "plan_lines"
    __table_args__ = (
        CheckConstraint("packs > 0"),
        CheckConstraint("unit_price_kopecks >= 0"),
        CheckConstraint("(source = 'batch') = (batch_id IS NOT NULL)"),
        UniqueConstraint("plan_id", "household_id", "source", "sku_id", "batch_id"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("plans.id"))
    household_id: Mapped[str] = mapped_column(ForeignKey("households.id"))
    category: Mapped[str] = mapped_column(String(40))
    sku_id: Mapped[str] = mapped_column(ForeignKey("skus.id"))
    source: Mapped[str] = mapped_column(String(10))
    batch_id: Mapped[str | None] = mapped_column(ForeignKey("batches.id"), nullable=True)
    packs: Mapped[int]
    unit_price_kopecks: Mapped[int] = mapped_column(BigInteger)


class DemoUser(Base):
    __tablename__ = "demo_users"
    token: Mapped[str] = mapped_column(String(60), primary_key=True)
    role: Mapped[str] = mapped_column(String(20))  # store | fund | household
    store_id: Mapped[str | None] = mapped_column(ForeignKey("stores.id"), nullable=True)
    household_id: Mapped[str | None] = mapped_column(ForeignKey("households.id"), nullable=True)
