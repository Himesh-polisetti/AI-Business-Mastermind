from functools import lru_cache

from sqlalchemy import URL, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import get_settings

settings = get_settings()

DATABASE_URL = URL.create(
    drivername="mysql+pymysql",
    username=settings.mysql_user,
    password=settings.mysql_password,
    host=settings.mysql_host,
    port=settings.mysql_port,
    database=settings.mysql_database,
    query={"charset": "utf8mb4"},
)


@lru_cache
def get_engine() -> Engine:
    """Create the MySQL engine only when a database connection is first needed."""
    return create_engine(DATABASE_URL, pool_pre_ping=True, pool_recycle=3600)


@lru_cache
def get_session_factory():
    """Return the cached SQLAlchemy session factory."""
    return sessionmaker(
        bind=get_engine(), autoflush=False, autocommit=False, expire_on_commit=False
    )
