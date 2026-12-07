"""Связь пересчитанного плана с заменённым черновиком и причины замены.

Только добавляет необязательные столбцы: существующие планы, строки и утверждения не меняются,
у старых планов связи нет (NULL).
"""
from alembic import op
import sqlalchemy as sa

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('plans', sa.Column('replaces_plan_id', sa.Integer(), nullable=True))
    op.add_column('plans', sa.Column('replace_reasons', sa.JSON(), nullable=True))
    op.create_foreign_key('plans_replaces_plan_id_fkey', 'plans', 'plans', ['replaces_plan_id'], ['id'])


def downgrade() -> None:
    op.drop_constraint('plans_replaces_plan_id_fkey', 'plans', type_='foreignkey')
    op.drop_column('plans', 'replace_reasons')
    op.drop_column('plans', 'replaces_plan_id')
