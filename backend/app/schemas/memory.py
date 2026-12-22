from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class BusinessMemoryCreate(BaseModel):
    memory_type: str = Field(min_length=1, max_length=80)
    memory_content: str = Field(min_length=1)
    source_conversation_id: UUID | None = None


class BusinessMemoryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    memory_id: UUID
    user_id: UUID
    memory_type: str
    memory_content: str
    source_conversation_id: UUID | None
    created_at: datetime
    updated_at: datetime
