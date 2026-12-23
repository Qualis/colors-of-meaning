from typing import Dict, Literal

from pydantic import BaseModel, Field


class HealthComponentDataTransferObject(BaseModel):
    status: bool = Field(...)
    message: str = Field(...)


class LivenessResponseDataTransferObject(BaseModel):
    status: Literal["up", "down"] = Field(...)


class ReadinessResponseDataTransferObject(BaseModel):
    status: Literal["ready", "not_ready"] = Field(...)
    checks: Dict[str, HealthComponentDataTransferObject] = Field(default_factory=dict)
