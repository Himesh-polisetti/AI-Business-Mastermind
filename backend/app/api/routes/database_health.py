from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.database.dependencies import get_db

router = APIRouter(prefix="/database", tags=["database"])


@router.get("/health")
def database_health(db: Session = Depends(get_db)) -> dict[str, str]:
    """Check whether the configured MySQL database accepts a simple query."""
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection failed. Check MySQL service and .env settings.",
        ) from exc
