import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Heart Failure & Cardiovascular Risk Predictor",
    page_icon="❤️",
    layout="centered",
)

# ---------------------------------------------------------
# 1. Load dataset (uses local heart.csv if present, else fallback)
# ---------------------------------------------------------
@st.cache_data
def load_data():
    if os.path.exists("heart.csv"):
        df = pd.read_csv("heart.csv")
        source = "Loaded local heart.csv (918-patient UCI/Kaggle dataset)"
    else:
        # Lightweight synthetic fallback matching the 11 UCI Heart Failure features
        # so the app runs out-of-the-box before heart.csv is added.
        rng = np.random.default_rng(42)
        n = 500
        age = rng.integers(30, 77, size=n)
        sex = rng.choice(["M", "F"], size=n, p=[0.75, 0.25])
        cp = rng.choice(["ASY", "NAP", "ATA", "TA"], size=n, p=[0.5, 0.22, 0.2, 0.08])
        resting_bp = rng.integers(95, 180, size=n)
        chol = rng.integers(120, 360, size=n)
        fasting_bs = rng.choice([0, 1], size=n, p=[0.77, 0.23])
        resting_ecg = rng.choice(["Normal", "LVH", "ST"], size=n, p=[0.6, 0.2, 0.2])
        max_hr = rng.integers(75, 195, size=n)
        ex_angina = rng.choice(["N", "Y"], size=n, p=[0.6, 0.4])
        oldpeak = np.round(rng.uniform(0.0, 4.5, size=n), 1)
        st_slope = rng.choice(["Up", "Flat", "Down"], size=n, p=[0.43, 0.48, 0.09])

        # Risk score aligned with empirical feature weights in the dataset
        logit = (
            0.04 * (age - 50)
            + np.where(sex == "M", 0.6, -0.4)
            + np.where(cp == "ASY", 1.1, -0.5)
            + np.where(ex_angina == "Y", 1.1, -0.3)
            + np.where(st_slope == "Flat", 1.2, np.where(st_slope == "Down", 0.9, -1.0))
            + 0.45 * oldpeak
            - 0.02 * (max_hr - 135)
            + 0.5 * fasting_bs
        )
        prob = 1 / (1 + np.exp(-logit))
        target = (rng.uniform(0, 1, size=n) < prob).astype(int)

        df = pd.DataFrame({
            "Age": age,
            "Sex": sex,
            "ChestPainType": cp,
            "RestingBP": resting_bp,
            "Cholesterol": chol,
            "FastingBS": fasting_bs,
            "RestingECG": resting_ecg,
            "MaxHR": max_hr,
            "ExerciseAngina": ex_angina,
            "Oldpeak": oldpeak,
            "ST_Slope": st_slope,
            "HeartDisease": target,
        })
        source = "Demo mode (add heart.csv to the repo folder to train on the real 918-patient dataset)"
    return df, source


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df.drop(columns=["HeartDisease"])
    y = df["HeartDisease"]

    num_cols = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
    cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    return model, accuracy


# ---------------------------------------------------------
# 2. Streamlit User Interface
# ---------------------------------------------------------
st.title("❤️ Heart Failure / Cardiovascular Risk Predictor")
st.caption("Educational machine learning demo — not a medical diagnostic tool.")

df, data_source = load_data()
model, test_acc = train_model(df)

st.info(f"**Data status:** {data_source} | **Validation accuracy:** {test_acc:.1%}")

st.subheader("Enter Patient Clinical Parameters")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age (years)", min_value=20, max_value=90, value=54)
    sex = st.selectbox("Sex", options=["M", "F"], format_func=lambda x: "Male (M)" if x == "M" else "Female (F)")
    chest_pain = st.selectbox(
        "Chest Pain Type",
        options=["ASY", "NAP", "ATA", "TA"],
        format_func=lambda x: {
            "ASY": "ASY — Asymptomatic",
            "NAP": "NAP — Non-Anginal Pain",
            "ATA": "ATA — Atypical Angina",
            "TA": "TA — Typical Angina",
        }[x],
    )
    st_slope = st.selectbox(
        "Peak Exercise ST Slope",
        options=["Up", "Flat", "Down"],
        format_func=lambda x: {
            "Up": "Up — Upsloping",
            "Flat": "Flat — Flat",
            "Down": "Down — Downsloping",
        }[x],
    )
    exercise_angina = st.selectbox(
        "Exercise-Induced Angina",
        options=["N", "Y"],
        format_func=lambda x: "Yes (Y)" if x == "Y" else "No (N)",
    )
    oldpeak = st.slider("Oldpeak (ST depression)", min_value=0.0, max_value=6.0, value=1.0, step=0.1)

with col2:
    max_hr = st.slider("Max Heart Rate Achieved (bpm)", min_value=60, max_value=210, value=140)
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=130)
    cholesterol = st.number_input("Serum Cholesterol (mg/dL)", min_value=0, max_value=600, value=220)
    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dL",
        options=[0, 1],
        format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
    )
    resting_ecg = st.selectbox(
        "Resting ECG",
        options=["Normal", "ST", "LVH"],
        format_func=lambda x: {
            "Normal": "Normal",
            "ST": "ST — ST-T Wave Abnormality",
            "LVH": "LVH — Left Ventricular Hypertrophy",
        }[x],
    )

# ---------------------------------------------------------
# 3. Prediction Output
# ---------------------------------------------------------
if st.button("Predict Cardiovascular Risk", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope,
    }])

    prob = model.predict_proba(input_df)[0][1]
    pred = int(prob >= 0.5)

    st.divider()
    st.subheader("Prediction Result")

    if pred == 1:
        st.error(f"**Elevated Risk Flagged** — Estimated probability: **{prob:.1%}**")
    else:
        st.success(f"**Lower Risk Indicated** — Estimated probability: **{prob:.1%}**")

    st.progress(float(prob))

    st.markdown("**Key Drivers Entered:**")
    st.write(
        f"- **Exercise & ECG indicators:** ST Slope = `{st_slope}`, Exercise Angina = `{exercise_angina}`, "
        f"Oldpeak = `{oldpeak}`, Max HR = `{max_hr} bpm`"
    )
    st.write(
        f"- **Demographics & Symptoms:** Age = `{age}`, Sex = `{sex}`, Chest Pain Type = `{chest_pain}`"
    )