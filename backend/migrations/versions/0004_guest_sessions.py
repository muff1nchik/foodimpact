"""Реестр ограниченных по сроку гостевых схем демостенда."""

from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "guest_sessions",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        schema="public",
    )


def downgrade() -> None:
    connection = op.get_bind()
    for key in connection.scalars(sa.text("SELECT token_hash FROM public.guest_sessions")):
        connection.execute(sa.schema.DropSchema("guest_" + key[:48], cascade=True))
    op.drop_table("guest_sessions", schema="public")
