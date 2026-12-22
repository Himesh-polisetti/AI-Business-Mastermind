from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.database.dependencies import get_db
from backend.app.database.repositories.conversations import get_conversation
from backend.app.database.repositories.memories import create_memory, list_user_memories
from backend.app.database.repositories.users import get_user
from backend.app.schemas.memory import BusinessMemoryCreate, BusinessMemoryRead

router = APIRouter(prefix="/users", tags=["business memory"])


@router.post(
    "/{user_id}/memories",
    response_model=BusinessMemoryRead,
    status_code=status.HTTP_201_CREATED,
)
def add_business_memory(
    user_id: str,
    payload: BusinessMemoryCreate,
    db: Session = Depends(get_db),
) -> BusinessMemoryRead:
    if get_user(db, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    source_conversation_id = (
        str(payload.source_conversation_id) if payload.source_conversation_id else None
    )
    if source_conversation_id:
        conversation = get_conversation(db, source_conversation_id)
        if conversation is None or conversation.user_id != user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Source conversation does not belong to this user.",
            )

    return create_memory(
        db,
        user_id=user_id,
        memory_type=payload.memory_type,
        memory_content=payload.memory_content,
        source_conversation_id=source_conversation_id,
    )


@router.get("/{user_id}/memories", response_model=list[BusinessMemoryRead])
def read_business_memories(
    user_id: str, db: Session = Depends(get_db)
) -> list[BusinessMemoryRead]:
    if get_user(db, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return list_user_memories(db, user_id)
