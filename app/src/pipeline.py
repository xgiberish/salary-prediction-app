import logging
from pathlib import Path

from app.src.clean_data import clean_salary_data
from app.db.supabase import upload_dataframe

# -----------------------------
# Logging setup
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("app")


# -----------------------------
# Paths (project-root safe)
# -----------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]  # app/src -> project root

RAW_PATH = ROOT_DIR / "data" / "ds_salaries.csv"
CLEAN_PATH = ROOT_DIR / "app" / "data" / "cleaned_salaries.csv"


# -----------------------------
# Pipeline
# -----------------------------
def run_pipeline():
    logger.info("========== PIPELINE START ==========")

    try:
        # 1. Validate input file exists
        if not RAW_PATH.exists():
            logger.error(f"Raw dataset not found: {RAW_PATH}")
            raise FileNotFoundError(RAW_PATH)

        logger.info(f"Loading raw data: {RAW_PATH}")

        # 2. Clean data
        df_cleaned = clean_salary_data(str(RAW_PATH), str(CLEAN_PATH))

        if df_cleaned is None or df_cleaned.empty:
            logger.error("Cleaning returned empty dataset")
            raise ValueError("Empty dataframe after cleaning")

        logger.info(f"Cleaned dataset shape: {df_cleaned.shape}")

        # 3. Upload to Supabase
        logger.info("Uploading cleaned data to Supabase...")
        upload_dataframe(df_cleaned, "salaries")

        logger.info("========== PIPELINE SUCCESS ==========")

    except Exception as e:
        logger.error("========== PIPELINE FAILED ==========")
        logger.error(f"Error: {e}")
        raise


# -----------------------------
# Entry point
# -----------------------------
if __name__ == "__main__":
    run_pipeline()