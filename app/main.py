from fastapi import FastAPI
from app.routers import chat
from app.utils.logger import setup_logger

# Initialize logger
logger = setup_logger()

app = FastAPI()

# Include routes
app.include_router(chat.router)

logger.info("FastAPI application started successfully")