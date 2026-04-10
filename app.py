import streamlit as st
import pandas as pd
import requests
import json

import matplotlib.pyplot as plt
import seaborn as sns

st.title("💼 Data Science Salary Dashboard")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/cleaned_salaries.csv")

# =========================
# SHOW DATA
# =========================
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# =========================
# METRICS
# =========================
with open("app/models/metrics.json") as f:
    metrics = json.load(f)

st.subheader("🤖 Model Info")
st.json(metrics)

# =========================
# EDA SECTION
# =========================
st.subheader("📈 Salary Distribution")

fig, ax = plt.subplots()
ax.hist(df["salary_in_usd"], bins=50)
ax.set_title("Salary Distribution")
ax.set_xlabel("Salary (USD)")
ax.set_ylabel("Frequency")

st.pyplot(fig)

st.subheader("💡 Salary by Experience Level")

fig, ax = plt.subplots()
df.groupby("experience_level")["salary_in_usd"].mean().plot(kind="bar", ax=ax)

ax.set_title("Average Salary by Experience Level")
ax.set_ylabel("Salary (USD)")

st.pyplot(fig)

st.subheader("🏢 Salary by Company Size")

fig, ax = plt.subplots()
df.groupby("company_size")["salary_in_usd"].mean().plot(kind="bar", ax=ax)

ax.set_title("Average Salary by Company Size")

st.pyplot(fig)

st.subheader("🌍 Top Paying Locations")

top_locations = (
    df.groupby("company_location")["salary_in_usd"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

fig, ax = plt.subplots()
top_locations.plot(kind="bar", ax=ax)

ax.set_title("Top 10 Locations by Salary")

st.pyplot(fig)

st.subheader("🔥 Feature Correlation Heatmap")

# Copy dataframe
df_corr = df.copy()

# Encode categorical for correlation
df_corr["experience_level"] = df_corr["experience_level"].map({"EN": 0, "MI": 1, "SE": 2, "EX": 3})
df_corr["company_size"] = df_corr["company_size"].map({"S": 0, "M": 1, "L": 2})

# Convert remaining categorical columns
df_corr = pd.get_dummies(df_corr, drop_first=True)

# Correlation matrix
corr = df_corr.corr()

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(corr, cmap="coolwarm", ax=ax)

st.pyplot(fig)
# =========================
# PREDICTION SECTION
# =========================
st.subheader("🔮 Predict Salary")

experience_level = st.selectbox("Experience Level", ["EN", "MI", "SE", "EX"])
employment_type = st.selectbox("Employment Type", ["FT", "PT", "CT", "FL"])
company_location = st.text_input("Company Location", "US")
remote_ratio = st.slider("Remote Ratio", 0, 100, 50)
company_size = st.selectbox("Company Size", ["S", "M", "L"])

if st.button("Predict"):

    payload = {
        "experience_level": experience_level,
        "employment_type": employment_type,
        "company_location": company_location,
        "remote_ratio": remote_ratio,
        "company_size": company_size
    }

    try:
        res = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload
        )

        result = res.json()

        st.success(f"💰 Salary: ${result['prediction']:,.0f}")
        st.info(result["narrative"])

    except:
        st.error("⚠️ API not running")