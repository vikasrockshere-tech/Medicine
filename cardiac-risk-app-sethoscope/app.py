import io
import os
import wave
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from urllib.request import urlretrieve


def decode_wav_audio(audio_bytes):
    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
        if wav_file.getcomptype() != "NONE":
            raise ValueError("Only uncompressed PCM WAV audio is supported.")
        if wav_file.getsampwidth() != 2:
            raise ValueError("Please use 16-bit PCM WAV audio.")

        channels = wav_file.getnchannels()
        if channels not in (1, 2):
            raise ValueError("Please use mono or stereo WAV audio.")

        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        raw_audio = wav_file.readframes(frame_count)

    samples = np.frombuffer(raw_audio, dtype="<i2")
    expected_samples = frame_count * channels
    if frame_count == 0 or len(samples) != expected_samples:
        raise ValueError("The WAV file is empty or incomplete.")

    if channels == 2:
        samples = samples.reshape(-1, 2).astype(np.float32).mean(axis=1)

    return samples.astype(np.float32) / 32768.0, sample_rate


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Cardiac Risk Screening Prototype",
    page_icon="❤️",
    layout="wide",
)

# =====================================================
# DATA & MODEL SETUP
# =====================================================

MODEL_FILE = "heart_model.pkl"

DATA_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/00519/"
    "heart_failure_clinical_records_dataset.csv"
)

DATA_FILE = "heart_failure_clinical_records_dataset.csv"


@st.cache_resource
def load_or_train_model():

    if not os.path.exists(MODEL_FILE):

        urlretrieve(DATA_URL, DATA_FILE)

        df = pd.read_csv(DATA_FILE)

        y = df["DEATH_EVENT"]

        # Remove target and leakage column
        X = df.drop(columns=["DEATH_EVENT", "time"])

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )

        model = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "features": X.columns.tolist(),
        }

        joblib.dump(
            {
                "model": model,
                "metrics": metrics,
            },
            MODEL_FILE,
        )

    bundle = joblib.load(MODEL_FILE)

    return bundle["model"], bundle["metrics"]


model, metrics = load_or_train_model()

# =====================================================
# HEADER
# =====================================================

st.title("❤️ Cardiac Risk Screening Prototype")

st.warning(
    """
    **Educational Student Prototype**

    Trained on the public UCI Heart Failure Clinical Records dataset
    (299 records).

    **Not validated for clinical diagnosis or real-world medical decisions.**
    """
)

# =====================================================
# SIDEBAR INPUTS
# =====================================================

st.sidebar.header("Patient Clinical Markers")

age = st.sidebar.slider(
    "Age",
    40,
    95,
    60,
)

ejection_fraction = st.sidebar.slider(
    "Ejection Fraction (%)",
    14,
    80,
    38,
    help="Normal range: 55% – 70%",
)

serum_creatinine = st.sidebar.slider(
    "Serum Creatinine (mg/dL)",
    0.5,
    9.4,
    1.1,
    0.1,
    help="Normal range: 0.7 – 1.3 mg/dL",
)

serum_sodium = st.sidebar.slider(
    "Serum Sodium (mEq/L)",
    113,
    148,
    137,
    help="Normal range: 135 – 145 mEq/L",
)

platelets = st.sidebar.number_input(
    "Platelets",
    min_value=25000,
    max_value=850000,
    value=263000,
)

creatinine_phosphokinase = st.sidebar.number_input(
    "Creatinine Phosphokinase (CPK)",
    min_value=23,
    max_value=7861,
    value=250,
)

anaemia = st.sidebar.checkbox("Anaemia")
diabetes = st.sidebar.checkbox("Diabetes")
high_blood_pressure = st.sidebar.checkbox("High Blood Pressure")
smoking = st.sidebar.checkbox("Smoking")

sex_option = st.sidebar.radio(
    "Sex",
    ["Female", "Male"],
)

sex = 1 if sex_option == "Male" else 0

# =====================================================
# BUILD INPUT DATAFRAME
# =====================================================

input_df = pd.DataFrame(
    {
        "age": [age],
        "anaemia": [int(anaemia)],
        "creatinine_phosphokinase": [creatinine_phosphokinase],
        "diabetes": [int(diabetes)],
        "ejection_fraction": [ejection_fraction],
        "high_blood_pressure": [int(high_blood_pressure)],
        "platelets": [platelets],
        "serum_creatinine": [serum_creatinine],
        "serum_sodium": [serum_sodium],
        "sex": [sex],
        "smoking": [int(smoking)],
    }
)

# =====================================================
# MODEL PERFORMANCE
# =====================================================

st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Accuracy",
        f"{metrics['accuracy']:.1%}",
    )

with col2:
    st.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.1%}",
    )

st.markdown("---")

# =====================================================
# PREDICTION BUTTON
# =====================================================

if st.button(
    "Calculate Risk Score",
    type="primary",
):

    probability = model.predict_proba(input_df)[0][1]

    risk_percent = probability * 100

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Risk Probability",
        f"{risk_percent:.1f}%",
    )

    st.progress(float(probability))

    # ==============================================
    # RISK CATEGORY
    # ==============================================

    if risk_percent < 30:
        category = "Low Risk"

    elif risk_percent < 60:
        category = "Moderate Risk"

    else:
        category = "High Risk"

    st.info(f"Risk Category: **{category}**")

    # ==============================================
    # CLINICAL FLAG
    # ==============================================

    if risk_percent >= 50:

        st.error(
            """
            Elevated Risk Flagged:
            Consider closer cardiac monitoring and
            kidney function review.
            """
        )

    else:

        st.success(
            """
            Lower Risk Profile:
            Key clinical markers align closer
            to the lower-risk group.
            """
        )

    # ==============================================
    # FEATURE IMPORTANCE
    # ==============================================

    st.subheader("Top Biological Risk Contributors")

    importance_df = pd.DataFrame(
        {
            "Feature": model.feature_names_in_,
            "Importance": model.feature_importances_,
        }
    )

    importance_df = (
        importance_df.sort_values(
            by="Importance",
            ascending=False,
        )
        .head(5)
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"],
    )

    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.set_title(
        "Top 5 Features Learned by the Random Forest"
    )

    ax.invert_yaxis()

    st.pyplot(fig)

    # ==============================================
    # INPUT SUMMARY
    # ==============================================

    with st.expander(
        "View Input Summary Sent to AI"
    ):
        st.dataframe(
            input_df,
            use_container_width=True,
        )

# =====================================================
# DIGITAL STETHOSCOPE PROTOTYPE
# =====================================================

st.markdown("---")
st.header("Digital Stethoscope Prototype")
st.warning(
    "Educational audio viewer only. It does not detect heart conditions or provide "
    "medical advice. Do not upload identifiable patient recordings."
)

record_tab, upload_tab = st.tabs(["Record with microphone", "Upload WAV"])

with record_tab:
    recording = st.audio_input("Record a heart sound")
    if recording is not None:
        audio_bytes = recording.getvalue()
        st.audio(audio_bytes, format="audio/wav")

with upload_tab:
    uploaded_audio = st.file_uploader(
        "Choose an uncompressed 16-bit PCM WAV recording",
        type=["wav"],
        key="heart_sound_upload",
    )
    if uploaded_audio is not None:
        audio_bytes = uploaded_audio.getvalue()
        st.audio(audio_bytes, format="audio/wav")

if "audio_bytes" in locals():
    try:
        samples, sample_rate = decode_wav_audio(audio_bytes)
    except (wave.Error, EOFError, ValueError) as exc:
        st.error(f"Could not read this recording: {exc}")
    else:
        duration = len(samples) / sample_rate
        st.caption(
            f"Duration: {duration:.1f} seconds · Sample rate: {sample_rate:,} Hz"
        )

        stride = max(1, len(samples) // 10000)
        time_axis = np.arange(0, len(samples), stride) / sample_rate
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(time_axis, samples[::stride], linewidth=0.7, color="#2563eb")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.set_title("Recorded Heart Sound Waveform")
        ax.grid(alpha=0.2)
        st.pyplot(fig)

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    """
    This educational prototype demonstrates how
    machine learning can identify risk patterns in
    public heart failure datasets.

    It is not a medical device, diagnostic system,
    or substitute for professional clinical judgement.
    """
)