import google.generativeai as genai
import logging
from app.config import GEMINI_API_KEY

logger = logging.getLogger("app")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")


def get_gemini_response(system_prompt: str, user_message: str) -> str:
    try:
        logger.info("Sending request to Gemini...")

        full_prompt = f"""
{system_prompt}

USER QUESTION:
{user_message}
"""

        response = model.generate_content(full_prompt)

        logger.info("Received response from Gemini")

        return response.text

    except Exception as e:
        logger.error(f"Gemini error: {e}")
        return "Error: Unable to generate response at the moment."