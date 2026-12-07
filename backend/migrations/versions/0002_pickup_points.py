"""Пункты выдачи и привязка семьи к пункту.

Только добавляет таблицу и необязательный столбец: существующие семьи, партии
и утверждённые планы не меняются, семьи остаются без пункта («Пункт не назначен»).
"""
from alembic import op
import sqlalchemy as sa

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'pickup_points',
        sa.Column('id', sa.String(length=40), nullable=False),
        sa.Column('name', sa.String(length=120), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.add_column('households', sa.Column('pickup_point_id', sa.String(length=40), nullable=True))
    op.create_foreign_key(
        'households_pickup_point_id_fkey', 'households', 'pickup_points', ['pickup_point_id'], ['id']
    )


def downgrade() -> None:
    op.drop_constraint('households_pickup_point_id_fkey', 'households', type_='foreignkey')
    op.drop_column('households', 'pickup_point_id')
    op.drop_table('pickup_points')
