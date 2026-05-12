import structlog
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()
logger = structlog.get_logger(__name__)


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: int  # 1–5
    comment: str = ""


@router.post("/")
async def submit_feedback(body: FeedbackRequest) -> dict:
    logger.info("feedback.received", rating=body.rating, comment=body.comment[:100])
    # TODO: persist to DB / send to eval pipeline
    return {"status": "received"}
