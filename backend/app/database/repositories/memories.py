from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import UserBusinessMemory


def create_memory(
    db: Session,
    *,
    user_id: str,
    memory_type: str,
    memory_content: str,
    source_conversation_id: str | None,
) -> UserBusinessMemory:
    memory = UserBusinessMemory(
        user_id=user_id,
        memory_type=memory_type,
        memory_content=memory_content,
        source_conversation_id=source_conversation_id,
    )
    db.add(memory)
    db.commit()
    db.refresh(memory)
    return memory


def list_user_memories(db: Session, user_id: str) -> list[UserBusinessMemory]:
    statement = (
        select(UserBusinessMemory)
        .where(UserBusinessMemory.user_id == user_id)
        .order_by(UserBusinessMemory.updated_at.desc())
    )
    return list(db.scalars(statement).all())
