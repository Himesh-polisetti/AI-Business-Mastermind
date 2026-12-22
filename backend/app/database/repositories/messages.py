from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import Conversation, Message, utc_now


def create_message(
    db: Session,
    *,
    conversation: Conversation,
    role: str,
    content: str,
    message_metadata: dict | None,
) -> Message:
    message = Message(
        conversation=conversation,
        role=role,
        content=content,
        message_metadata=message_metadata,
    )
    conversation.updated_at = utc_now()
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def list_messages(
    db: Session, *, conversation_id: str, limit: int = 100, offset: int = 0
) -> list[Message]:
    statement = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc(), Message.message_id.asc())
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(statement).all())


def list_recent_messages(
    db: Session, *, conversation_id: str, limit: int = 12
) -> list[Message]:
    """Return the most recent messages in chronological order for LLM context."""
    statement = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.message_id.desc())
        .limit(limit)
    )
    return list(reversed(db.scalars(statement).all()))
