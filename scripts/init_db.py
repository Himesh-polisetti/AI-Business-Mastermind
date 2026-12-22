"""Create the initial MySQL tables for local development.

Run from the repository root after creating the database:
    python -m scripts.init_db
"""

from backend.app.database.base import Base
from backend.app.database import models  # noqa: F401 - registers ORM models with Base
from backend.app.database.session import get_engine


def main() -> None:
    Base.metadata.create_all(bind=get_engine())
    print("Database tables created successfully.")


if __name__ == "__main__":
    main()
