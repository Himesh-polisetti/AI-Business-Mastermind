from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class MessageCreate(BaseModel):
    role: Literal["user", "assistant", "tool", "system"]
    content: str = Field(min_length=1)
    metadata: dict | None = None


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    message_id: UUID
    conversation_id: UUID
    role: str
    content: str
    metadata: dict | None = Field(validation_alias="message_metadata")
    created_at: datetime
