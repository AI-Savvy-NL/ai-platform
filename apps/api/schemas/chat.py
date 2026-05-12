from pydantic import BaseModel, Field


class Citation(BaseModel):
    index: int
    text: str
    source: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    collection: str = "documents"
    top_k: int = Field(default=3, ge=1, le=10)


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    model: str
    latency_ms: float
