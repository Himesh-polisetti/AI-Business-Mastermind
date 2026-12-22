from collections.abc import Generator

from sqlalchemy.orm import Session

from backend.app.database.session import get_session_factory


def get_db() -> Generator[Session, None, None]:
    """Provide one SQLAlchemy session per request and always close it."""
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()
