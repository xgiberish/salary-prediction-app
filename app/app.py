from pathlib import Path
import streamlit as st
import pandas as pd
import requests
import json
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Salary Intelligence Dashboard",
    page_icon="💼",
    layout="wide"
)

# =========================
# LOAD DATA + METRICS
# =========================
df = pd.read_csv("data/cleaned_salaries.csv")

with open(BASE_DIR / "models" / "metrics.json") as f:
    metrics = json.load(f)

# =========================
# SIDEBAR NAVIGATION
# =========================
st.sidebar.title("🧭 Navigation")

page = st.sidebar.radio(
    "Go to",
    ["🏠 Overview", "📊 Dataset", "📈 EDA Insights","🧠 Model Insights", "🔮 Prediction", "🤖 Ask Gemini"]
)



# =========================
# GEMINI CHAT STATE
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []

# =========================
# OVERVIEW PAGE
# =========================
if page == "🏠 Overview":
    st.title("Salary Intelligence Dashboard")

    st.markdown("""
    ### Welcome
    This dashboard helps you explore **Data Science salary trends worldwide**, understand key drivers like experience,
    company size, and location, and predict salaries using machine learning.

    Use the sidebar to navigate between:
    - Dataset exploration
    - EDA visualizations
    - Salary prediction model
    - AI assistant (Gemini)
    """)

    st.success("Navigate through the dashboard to explore market trends, analyze key drivers, and generate salary predictions.")
# =========================
# DATA PAGE
# =========================
elif page == "📊 Dataset":
    st.title("📊 Dataset Explorer")

    st.markdown("""
    This section allows you to inspect the raw structure of the dataset used for training the model.
    """)

    st.dataframe(df, use_container_width=True)

    st.subheader("Quick Summary")

    row1_col1, row1_col2, row1_col3 = st.columns(3)
    row2_col1, row2_col2, row2_col3 = st.columns(3)

    with row1_col1:
        st.metric("Total Entries", f"{len(df):,}")

    with row1_col2:
        st.metric("Countries", df["company_location"].nunique())

    with row1_col3:
        st.metric("Avg Salary", f"${df['salary_in_usd'].mean():,.0f}")

    with row2_col1:
        st.metric("Median Salary", f"${df['salary_in_usd'].median():,.0f}")

    with row2_col2:
        st.metric("Highest Salary", f"${df['salary_in_usd'].max():,}")

    with row2_col3:
        st.metric("Lowest Salary", f"${df['salary_in_usd'].min():,}")

# =========================
# EDA PAGE
# =========================
elif page == "📈 EDA Insights":
    st.title("📈 Exploratory Data Analysis")

    st.markdown("""
    Here we explore salary patterns across experience, company size, and geography.
    """)

    # Salary distribution
    st.subheader("Salary Distribution")
    fig, ax = plt.subplots()
    ax.hist(df["salary_in_usd"], bins=50)
    ax.set_title("Salary Distribution")
    ax.set_xlabel("USD Salary")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)

    # Experience
    st.subheader("Experience vs Salary")
    fig, ax = plt.subplots()
    df.groupby("experience_level")["salary_in_usd"].mean().plot(kind="bar", ax=ax)
    ax.set_ylabel("Average Salary (USD)")
    st.pyplot(fig)

    # Company size
    st.subheader("Company Size Impact")
    fig, ax = plt.subplots()
    df.groupby("company_size")["salary_in_usd"].mean().plot(kind="bar", ax=ax)
    st.pyplot(fig)

    # Locations
    st.subheader("Top Paying Locations")
    top_locations = (
        df.groupby("company_location")["salary_in_usd"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots()
    top_locations.plot(kind="bar", ax=ax)
    st.pyplot(fig)

# =========================
# MODEL INSIGHTS PAGE
# =========================
elif page == "🧠 Model Insights":
    st.title("🧠 Model Insights & Performance")

    st.markdown("""
    This section evaluates how well the machine learning model performs.

    We compare predictions against actual salaries and analyze errors to understand:
    - Accuracy
    - Bias
    - Reliability
    """)

    try:
        # =========================
        # LOAD PREDICTIONS (FIXED)
        # =========================
        pred_df = pd.read_csv(BASE_DIR / "models" / "predictions.csv")

        # =========================
        # 1. PRED VS ACTUAL
        # =========================
        st.subheader("🎯 Predictions vs Actual")

        st.markdown("""
        Each point represents a prediction.
        The closer points are to the diagonal line, the better the model.
        """)

        fig, ax = plt.subplots()

        ax.scatter(pred_df["actual"], pred_df["predicted"], alpha=0.5)

        min_val = min(pred_df["actual"].min(), pred_df["predicted"].min())
        max_val = max(pred_df["actual"].max(), pred_df["predicted"].max())

        ax.plot([min_val, max_val], [min_val, max_val], linestyle='--')

        ax.set_xlabel("Actual Salary")
        ax.set_ylabel("Predicted Salary")
        ax.set_title("Model Accuracy")

        st.pyplot(fig)

        # =========================
        # 2. RESIDUALS
        # =========================
        st.subheader("📉 Prediction Errors (Residuals)")

        pred_df["error"] = pred_df["actual"] - pred_df["predicted"]

        st.markdown("""
        This shows how far predictions deviate from real values.
        A good model has errors centered around 0.
        """)

        fig, ax = plt.subplots()
        ax.hist(pred_df["error"], bins=50)

        ax.set_title("Error Distribution")
        ax.set_xlabel("Error (Actual - Predicted)")

        st.pyplot(fig)

        st.subheader("📊 Model Performance Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric("R² Score", f"{metrics['r2']:.3f}")
        col2.metric("MAE", f"${metrics['mae']:,.0f}")
        col3.metric("RMSE", f"${metrics['rmse']:,.0f}")

    except Exception as e:
        st.error(f"⚠️ Predictions not found or error loading files: {e}")
# =========================
# PREDICTION PAGE
# =========================
elif page == "🔮 Prediction":
    st.title("🔮 Salary Prediction Engine")

    st.markdown("""
    Enter job details below to estimate expected salary using the trained ML model.
    """)

    col1, col2 = st.columns(2)

    with col1:
        experience_level = st.selectbox("Experience Level", ["EN", "MI", "SE", "EX"])
        employment_type = st.selectbox("Employment Type", ["FT", "PT", "CT", "FL"])
        company_location = st.text_input("Company Location", "US")

    with col2:
        remote_ratio = st.slider("Remote Ratio", 0, 100, 50)
        company_size = st.selectbox("Company Size", ["S", "M", "L"])

    if st.button("🚀 Predict Salary"):
        payload = {
            "experience_level": experience_level,
            "employment_type": employment_type,
            "company_location": company_location,
            "remote_ratio": remote_ratio,
            "company_size": company_size
        }

        try:
            res = requests.post("http://127.0.0.1:8000/predict", json=payload)
            result = res.json()

            st.success(f"💰 Predicted Salary: ${result['prediction']:,.0f}")
            st.info(result["narrative"])

        except Exception as e:
            st.error(f"API error: {e}")

    st.markdown("---")
    st.subheader("📊 Model Performance")

    # metrics_df = pd.DataFrame({
    #     "Metric": ["R² Score", "Mean Absolute Error", "Root Mean Squared Error"],
    #     "Value": [
    #         f"{metrics['r2']:.3f}",
    #         f"${metrics['mae']:,.0f}",
    #         f"${metrics['rmse']:,.0f}"
    #     ]
    # })

    # st.table(metrics_df)

    st.metric(
        label="R² Score",
        value=f"{metrics['r2']:.3f}",
        help="Indicates how well the model explains variance (closer to 1 is better)"
    )

# =========================
# GEMINI AI PAGE (CHAT)
# =========================
elif page == "🤖 Ask Gemini":
    st.title("🤖 Gemini AI Assistant")

    st.markdown("""
    Ask anything about salary trends, dataset insights, or predictions.
    """)

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    prompt = st.chat_input("Ask Gemini about salaries...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            response = requests.post(
                "http://localhost:8000/chat",
                json={"message": prompt}
            )

            ai_response = response.json().get("response", "No response")

        except Exception as e:
            ai_response = f"Error connecting to backend: {e}"

        st.session_state.messages.append({"role": "assistant", "content": ai_response})

        with st.chat_message("assistant"):
            st.markdown(ai_response)

# =========================
# FLOATING GEMINI BUTTON (SIDEBAR UX)
# =========================
st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 Quick AI Access")

if st.sidebar.button("💬 Ask Gemini"):
    st.session_state.page = "🤖 Ask Gemini"