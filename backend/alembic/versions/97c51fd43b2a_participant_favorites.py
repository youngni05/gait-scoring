"""Store participant favorites per account."""
from alembic import op
import sqlalchemy as sa

revision = "97c51fd43b2a"
down_revision = "c15f48a703b2"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "participant_favorites",
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("participant_id", sa.Uuid(), sa.ForeignKey("participants.id", ondelete="CASCADE"), primary_key=True),
    )


def downgrade():
    op.drop_table("participant_favorites")
