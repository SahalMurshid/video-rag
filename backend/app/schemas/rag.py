from pydantic import BaseModel, Field
from typing import List

class QueryInput(BaseModel):
    query: str = Field(..., description="Query string evaluating video context.")
    n_frames: int = Field(default=3, ge=1, le=8)
    video_id: str

class QueryResponse(BaseModel):
    answer: str
    context_timestamps: List[float]
    context_files: List[str]
    model_used: str

class StatusResponse(BaseModel):
    video_id: str
    status: str
    progress: float
    message: str