import pandas as pd
import logging
from supabase import create_client
from app.config import SUPABASE_URL, SUPABASE_KEY

logger = logging.getLogger("app")


# -----------------------------
# SUPABASE CLIENT (lazy init)
# -----------------------------
def get_supabase():
    logger.info("Initializing Supabase client...")

    if not SUPABASE_URL or not SUPABASE_KEY:
        logger.error("Missing SUPABASE_URL or SUPABASE_KEY")
        raise ValueError("Supabase credentials not loaded")

    logger.info(f"Using Supabase URL: {SUPABASE_URL}")

    return create_client(SUPABASE_URL, SUPABASE_KEY)


# -----------------------------
# UPLOAD FUNCTION
# -----------------------------
def upload_dataframe(df, table_name: str):
    try:
        logger.info("========== SUPABASE UPLOAD START ==========")

        supabase = get_supabase()

        logger.info(f"Uploading {len(df)} rows to table: {table_name}")

        # Convert NaN → None
        data = df.where(pd.notnull(df), None).to_dict(orient="records")

        logger.info(f"Sample row: {data[0] if data else 'EMPTY'}")

        response = supabase.table(table_name).insert(data).execute()

        logger.info("Upload successful ✔")
        return response

    except Exception as e:
        logger.error("UPLOAD FAILED ❌")
        logger.error(str(e))
        raise