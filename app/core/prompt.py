import json
import logging
import pandas as pd

from app.db.supabase import get_supabase

logger = logging.getLogger("app")


# -----------------------------
# Fetch data from Supabase
# -----------------------------
def fetch_data_from_supabase(table_name: str):
    try:
        logger.info(f"Fetching data from Supabase table: {table_name}")

        supabase = get_supabase()
        response = supabase.table(table_name).select("*").execute()

        df = pd.DataFrame(response.data)

        if df.empty:
            raise ValueError(f"Table '{table_name}' is empty")

        logger.info(f"Fetched {len(df)} rows from Supabase")
        return df

    except Exception as e:
        logger.error(f"Failed to fetch Supabase data: {e}")
        raise


# -----------------------------
# Build Gemini context prompt
# -----------------------------
def prepare_data_intelligence():
    try:
        logger.info("Building AI context from Supabase + model metrics...")

        # 1. Load model metrics (trained artifact)
        with open("models/metrics.json", "r") as f:
            metrics = json.load(f)

        # 2. Load dataset from Supabase (SOURCE OF TRUTH)
        df = fetch_data_from_supabase("salaries")

        # 3. Data insights
        job_stats = (
            df.groupby("job_title")["salary_in_usd"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .to_dict()
        )

        top_country = (
            df.groupby("company_location")["salary_in_usd"]
            .mean()
            .idxmax()
        )

        total_records = len(df)

        logger.info("Successfully built intelligence context")

        # 4. Construct prompt
        return f"""
You are a Senior Data Science Salary Analyst AI.

Your role:
- Explain salary trends clearly
- Use data-driven insights
- Be concise, professional, and helpful

DATA INSIGHTS:
- Total records: {total_records}
- Highest paying country: {top_country}

Top 10 highest paying roles:
{job_stats}

MODEL PERFORMANCE:
- Model: {metrics.get('model', 'N/A')}
- MAE: {metrics.get('mae', 'N/A')}
- RMSE: {metrics.get('rmse', 'N/A')}
- R2 Score: {metrics.get('r2', 'N/A'):.2f}

INSTRUCTIONS:
- Use ONLY the provided data for explanations
- If asked for trends, base them on the dataset above
- If asked for charts, describe what the chart would show
- Keep answers simple, accurate, and business-focused
"""

    except Exception as e:
        logger.error(f"Error preparing context: {e}")

        return """
You are a Salary Analyst AI.

The system is currently in fallback mode.
Provide general advice about data science salary trends.
"""