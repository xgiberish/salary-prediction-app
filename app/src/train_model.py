import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import KFold, cross_validate
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# 1. LOAD DATA
df = pd.read_csv('data/cleaned_salaries.csv')

# 2. PREPROCESSING LOGIC
columns_to_drop = ["Unnamed: 0", "salary", "salary_currency", "job_title", "employee_residence"]
df = df.drop(columns=columns_to_drop, errors="ignore")

# Manual Ordinal Mapping
experience_map = {"EN": 0, "MI": 1, "SE": 2, "EX": 3}
size_map = {"S": 0, "M": 1, "L": 2}
df["experience_level"] = df["experience_level"].map(experience_map)
df["company_size"] = df["company_size"].map(size_map)

# 3. SEPARATE FEATURES AND TARGET
X = df.drop(columns=["salary_in_usd"])
y = df["salary_in_usd"]

# 4. DEFINE THE TRANSFORMER (This is where OneHotEncoder lives)
categorical_features = ["employment_type", "company_location"]
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ], remainder='passthrough'
)

# 5. CREATE THE PIPELINE
# This bundles the encoder and the model together as one object
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
])

# 6. CROSS-VALIDATION
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}

cv_results = cross_validate(rf_pipeline, X, y, cv=kf, scoring=scoring, return_train_score=True)

# 7. LOG RESULTS (Instructor Style)
performance_metrics = {
    'model': 'RandomForestRegressor',
    'mae': float(np.mean(-cv_results['test_mae'])),
    'mse': float(np.mean(-cv_results['test_mse'])),
    'rmse': float(np.mean(-cv_results['test_rmse'])),
    'r2': float(np.mean(cv_results['test_r2']))
}

print("\n--- Model Performance ---")
print(performance_metrics)

# 8. SAVE EVERYTHING
# Save the model pipeline (Encoder + RF)
joblib.dump(rf_pipeline, 'models/model.joblib')

# Save the metrics as JSON for the Streamlit dashboard
with open('models/metrics.json', 'w') as f:
    json.dump(performance_metrics, f)

print("\nSUCCESS: All files saved. You are ready for the API.")