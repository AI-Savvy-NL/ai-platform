from fastapi import APIRouter, HTTPException

from apps.api.schemas.chat import ChatRequest, ChatResponse
from apps.api.services.rag_service import RAGService

router = APIRouter()
_service = RAGService()


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        return await _service.answer(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
