from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.database.dependencies import get_db
from backend.app.database.repositories.conversations import (
    create_conversation,
    get_conversation,
    list_user_conversations,
)
from backend.app.database.repositories.messages import create_message, list_messages
from backend.app.database.repositories.users import get_user
from backend.app.schemas.conversation import ConversationCreate, ConversationRead
from backend.app.schemas.message import MessageCreate, MessageRead

router = APIRouter(tags=["conversations"])


@router.post("/conversations", response_model=ConversationRead, status_code=status.HTTP_201_CREATED)
def start_conversation(
    payload: ConversationCreate, db: Session = Depends(get_db)
) -> ConversationRead:
    if get_user(db, str(payload.user_id)) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return create_conversation(db, user_id=str(payload.user_id), title=payload.title)


@router.get("/users/{user_id}/conversations", response_model=list[ConversationRead])
def read_user_conversations(user_id: str, db: Session = Depends(get_db)) -> list[ConversationRead]:
    if get_user(db, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return list_user_conversations(db, user_id)


@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=MessageRead,
    status_code=status.HTTP_201_CREATED,
)
def add_message(
    conversation_id: str,
    payload: MessageCreate,
    db: Session = Depends(get_db),
) -> MessageRead:
    conversation = get_conversation(db, conversation_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
        )
    return create_message(
        db,
        conversation=conversation,
        role=payload.role,
        content=payload.content,
        message_metadata=payload.metadata,
    )


@router.get(
    "/conversations/{conversation_id}/messages", response_model=list[MessageRead]
)
def read_messages(
    conversation_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[MessageRead]:
    if get_conversation(db, conversation_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
        )
    return list_messages(db, conversation_id=conversation_id, limit=limit, offset=offset)
