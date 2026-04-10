from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import requests

app = FastAPI()

# 1. Load the model pipeline
model = joblib.load('models/model.joblib')

# 2. Define the input format (based on the columns you KEPT)
class SalaryInput(BaseModel):
    experience_level: str
    employment_type: str
    company_location: str
    remote_ratio: int
    company_size: str

@app.post("/predict")
def predict_salary(data: SalaryInput):
    # Convert input to DataFrame
    input_df = pd.DataFrame([data.model_dump()])
    
    # Map the ordinal features just like in training
    exp_map = {"EN": 0, "MI": 1, "SE": 2, "EX": 3}
    size_map = {"S": 0, "M": 1, "L": 2}
    input_df["experience_level"] = input_df["experience_level"].map(exp_map)
    input_df["company_size"] = input_df["company_size"].map(size_map)

    # 3. Predict
    prediction = model.predict(input_df)[0]

    # 4. Get LLM Insight (Ollama)
    narrative = "Analysis unavailable"
    try:
        prompt = f"As a data analyst, explain why a salary of ${prediction:,.0f} is reasonable for a {data.experience_level} level role in {data.company_location}. Keep it to 2 sentences."
        response = requests.post('http://localhost:11434/api/generate', 
                                 json={"model": "llama3", "prompt": prompt, "stream": False})
        narrative = response.json().get('response', '')
    except:
        pass

    return {
        "prediction": round(prediction, 2),
        "narrative": narrative
    }