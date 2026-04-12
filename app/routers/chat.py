from fastapi import APIRouter
from app.schemas.chat import ChatRequest
from app.services.gemini import get_gemini_response
from app.core.prompt import prepare_data_intelligence
import logging

router = APIRouter()
logger = logging.getLogger("app")


@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    logger.info(f"Incoming user message: {request.message}")

    system_prompt = prepare_data_intelligence()

    response = get_gemini_response(
        system_prompt,
        request.message
    )

    return {"response": response}