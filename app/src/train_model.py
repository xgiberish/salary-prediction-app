import pandas as pd
import numpy as np
import joblib
import json
import logging
import os
from sklearn.model_selection import KFold, cross_validate
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


from app.db.supabase import get_supabase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

def fetch_data_from_supabase(table_name: str):
    """Fetches all rows from a Supabase table and returns a DataFrame."""
    try:
        supabase = get_supabase()
        logger.info(f"Fetching data from Supabase table: {table_name}")
        

        response = supabase.table(table_name).select("*").execute()
        
        df = pd.DataFrame(response.data)
        if df.empty:
            raise ValueError(f"Table '{table_name}' is empty.")
            
        return df
    except Exception as e:
        logger.error(f"Failed to fetch data: {e}")
        raise

def train():
    # 1. Pull data from Supabase
    df = fetch_data_from_supabase("salaries")

    # 2. Preprocessing
    logger.info("Cleaning and mapping features")
    # Drop columns that aren't features or target
    columns_to_drop = ["id", "created_at", "Unnamed: 0", "salary", "salary_currency", "job_title", "employee_residence"]
    df = df.drop(columns=columns_to_drop, errors="ignore")

    experience_map = {"Entry-level": 0, "Mid-level": 1, "Senior": 2, "Executive": 3}
    size_map = {"Small": 0, "Medium": 1, "Large": 2}

    df["experience_level"] = df["experience_level"].map(experience_map)
    df["company_size"] = df["company_size"].map(size_map)

    # 3. Split features and target
    X = df.drop(columns=["salary_in_usd"])
    y = df["salary_in_usd"]

    categorical_features = ["employment_type", "company_location"]

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='passthrough'
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    # 4. Model Evaluation
    logger.info("Running cross-validation")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }

    cv_results = cross_validate(pipeline, X, y, cv=kf, scoring=scoring)

    metrics = {
        'model': 'RandomForestRegressor',
        'mae': float(np.mean(-cv_results['test_mae'])),
        'mse': float(np.mean(-cv_results['test_mse'])),
        'rmse': float(np.mean(-cv_results['test_rmse'])),
        'r2': float(np.mean(cv_results['test_r2']))
    }

    logger.info(f"Model performance: {metrics}")

    # 5. Saving Artifacts
    os.makedirs('models', exist_ok=True)
    joblib.dump(pipeline, 'models/model.joblib')

    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f)

    logger.info("Model and metrics saved successfully")
    # =========================
    # FINAL MODEL TRAINING
    # =========================
    pipeline.fit(X, y)

    # =========================
    # PREDICTIONS FOR UI
    # =========================
    y_pred = pipeline.predict(X)

    pred_df = pd.DataFrame({
        "actual": y,
        "predicted": y_pred
    })

    os.makedirs('models', exist_ok=True)
    pred_df.to_csv('models/predictions.csv', index=False)

    logger.info("Predictions saved successfully to models/predictions.csv")


if __name__ == "__main__":
    train()