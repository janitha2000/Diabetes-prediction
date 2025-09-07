# app.py
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os


st.set_page_config(page_title="Diabetes Predictor", layout="centered")
st.title("🩺 Diabetes Prediction App")
# Optional: automatic Kaggle download
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    KAGGLE_AVAILABLE = True
except:
    KAGGLE_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DATA_PATH = DATA_DIR / "diabetes.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "rf_model.joblib"

st.set_page_config(page_title="Diabetes Predictor", layout="centered")

# ---------- Download from Kaggle if missing ----------
if not DATA_PATH.exists() and KAGGLE_AVAILABLE:
    st.info("Downloading dataset from Kaggle...")
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files('uciml/pima-indians-diabetes-database', path=str(DATA_DIR), unzip=True)

# ---------- Load data ----------
@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None

df = load_data()

if df is None:
    st.warning(f"Could not find {DATA_PATH}. Please place 'diabetes.csv' in the 'data' folder manually.")
    uploaded = st.file_uploader("Upload diabetes.csv", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
    else:
        st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head())

# ---------- Preprocessing ----------
def preprocess(df):
    df = df.copy()
    cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[cols] = df[cols].replace(0, np.nan)
    imp = SimpleImputer(strategy="median")
    df[cols] = imp.fit_transform(df[cols])
    return df

# ---------- Train / Load model ----------
def train_and_save(df):
    df = preprocess(df)
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    joblib.dump(model, MODEL_PATH)
    return model, acc

def load_or_train(df):
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH), None
    else:
        return train_and_save(df)

if st.button("Train model"):
    with st.spinner("Training..."):
        model, acc = train_and_save(df)
    st.success(f"Model trained! Accuracy: {acc:.3f}")

model, _ = load_or_train(df)

# ---------- Prediction ----------
def user_input():
    st.sidebar.header("Patient info")
    return pd.DataFrame({
        "Pregnancies": [st.sidebar.number_input("Pregnancies", 0, 20, 0)],
        "Glucose": [st.sidebar.number_input("Glucose", 0, 300, 120)],
        "BloodPressure": [st.sidebar.number_input("BloodPressure", 0, 200, 70)],
        "SkinThickness": [st.sidebar.number_input("SkinThickness", 0, 100, 20)],
        "Insulin": [st.sidebar.number_input("Insulin", 0, 1000, 79)],
        "BMI": [st.sidebar.number_input("BMI", 0.0, 100.0, 32.0, format="%.1f")],
        "DiabetesPedigreeFunction": [st.sidebar.number_input("DiabetesPedigreeFunction", 0.0, 5.0, 0.5, format="%.3f")],
        "Age": [st.sidebar.number_input("Age", 0, 120, 33)]
    })

input_df = user_input()

# preprocess input
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
imp = SimpleImputer(strategy="median")
imp.fit(preprocess(df)[cols])
input_df[cols] = input_df[cols].replace(0, np.nan)
input_df[cols] = imp.transform(input_df[cols])

pred = model.predict(input_df)[0]
prob = model.predict_proba(input_df)[0,1] if hasattr(model, "predict_proba") else None

st.subheader("Prediction")
st.table(input_df)
st.write("Prediction (0=No, 1=Diabetes):", int(pred))
if prob:
    st.write(f"Probability: {prob:.3f}")

