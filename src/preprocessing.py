import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


# -----------------------------
# CONFIG
# -----------------------------
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

CAT_COLS = [
    "gender", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

TARGET = "Churn"
DROP_COLS = ["customerID"]

RAW_DATA_PATH = "data/customer_churn.csv"
PREPROCESSOR_PATH = "models/preprocessor.pkl"

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)


# -----------------------------
# CLEANING FUNCTION
# -----------------------------
def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # drop unnecessary columns
    df.drop(columns=DROP_COLS, inplace=True, errors="ignore")

    # convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # drop missing values
    df.dropna(subset=["TotalCharges"], inplace=True)

    # target encoding
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})

    return df


# -----------------------------
# PREPROCESSOR
# -----------------------------
def get_preprocessor() -> ColumnTransformer:

    num_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ("ohe", OneHotEncoder(
            drop="if_binary",
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUM_COLS),
            ("cat", cat_transformer, CAT_COLS)
        ],
        remainder="drop"
    )

    return preprocessor


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def run_preprocessing_pipeline():

    # load data
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"[INFO] Raw data loaded: {df.shape}")

    # clean data
    df_clean = clean_raw_data(df)

    # split
    df_train, df_test = train_test_split(
        df_clean,
        test_size=0.2,
        random_state=42,
        stratify=df_clean[TARGET]
    )

    # features & target
    X_train = df_train[NUM_COLS + CAT_COLS]
    y_train = df_train[TARGET]

    X_test = df_test[NUM_COLS + CAT_COLS]
    y_test = df_test[TARGET]

    # preprocessing
    preprocessor = get_preprocessor()

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # save preprocessor
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"[INFO] Preprocessor saved at: {PREPROCESSOR_PATH}")

    # save arrays
    np.save("data/X_train.npy", X_train_proc)
    np.save("data/X_test.npy", X_test_proc)
    np.save("data/y_train.npy", y_train.values)
    np.save("data/y_test.npy", y_test.values)

    print(f"[INFO] X_train shape: {X_train_proc.shape}")
    print(f"[INFO] X_test shape: {X_test_proc.shape}")
    print("[INFO] All arrays saved successfully")

    return X_train_proc, X_test_proc, y_train.values, y_test.values


# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    run_preprocessing_pipeline()