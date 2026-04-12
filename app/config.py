import os
from dotenv import load_dotenv
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = ROOT_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ---------------- DEBUG SAFETY CHECK ----------------
if not SUPABASE_URL:
    raise ValueError(f"❌ SUPABASE_URL is missing. Looked for .env at: {ENV_PATH}")

if not SUPABASE_KEY:
    raise ValueError(f"❌ SUPABASE_KEY is missing. Looked for .env at: {ENV_PATH}")