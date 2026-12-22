"""Create the initial MySQL tables for local development.

Run from the repository root after creating the database:
    python -m scripts.init_db
"""

from sqlalchemy import inspect, text
from backend.app.database.base import Base
from backend.app.database import models  # noqa: F401 - registers ORM models with Base
from backend.app.database.session import get_engine


def main() -> None:
    upgrade(get_engine())
    print("Database tables created/upgraded successfully.")


def upgrade(engine):
    """Create missing tables (including signup verification) and add project linkage without dropping data."""
    Base.metadata.create_all(bind=engine)
    if "project_id" not in {col["name"] for col in inspect(engine).get_columns("conversations")}:
        with engine.begin() as connection:
            if engine.dialect.name in ("mysql", "mariadb"):
                connection.execute(text(
                    "ALTER TABLE conversations ADD COLUMN project_id VARCHAR(36) NULL, "
                    "ADD CONSTRAINT fk_conversations_project FOREIGN KEY (project_id) "
                    "REFERENCES projects(project_id) ON DELETE SET NULL"
                ))
            else:
                connection.execute(text(
                    "ALTER TABLE conversations ADD COLUMN project_id VARCHAR(36) NULL "
                    "REFERENCES projects(project_id) ON DELETE SET NULL"
                ))
    # Existing conversations remain unassigned; new tables are created above.


if __name__ == "__main__":
    main()
