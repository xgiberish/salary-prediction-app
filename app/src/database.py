import os
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

URL = os.getenv("SUPABASE_URL")
KEY = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(URL, KEY)

def save_prediction(data, prediction, narrative):
    """Inserts a new prediction record into Supabase."""
    record = {
        "experience_level": data.experience_level,
        "employment_type": data.employment_type,
        "company_location": data.company_location,
        "remote_ratio": data.remote_ratio,
        "company_size": data.company_size,
        "predicted_salary": prediction,
        "llm_narrative": narrative
    }
    return supabase.table("salary_predictions").insert(record).execute()

def fetch_predictions():
    """Pulls all previous predictions for the Streamlit dashboard."""
    return supabase.table("salary_predictions").select("*").order("created_at", desc=True).execute()