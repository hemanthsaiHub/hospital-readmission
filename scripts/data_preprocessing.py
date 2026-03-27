"""
data_preprocessing.py
Cleans, encodes, and prepares patient data for ML modelling.
Run: python scripts/data_preprocessing.py
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

RAW_PATH    = os.path.join(os.path.dirname(__file__), "../data/patient_data.csv")
PROC_PATH   = os.path.join(os.path.dirname(__file__), "../data/processed_data.csv")
TRAIN_PATH  = os.path.join(os.path.dirname(__file__), "../data/train_data.csv")
TEST_PATH   = os.path.join(os.path.dirname(__file__), "../data/test_data.csv")
MODEL_DIR   = os.path.join(os.path.dirname(__file__), "../models")
os.makedirs(MODEL_DIR, exist_ok=True)


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"✅  Loaded {len(df):,} rows  |  {df.shape[1]} columns")
    return df


def inspect(df: pd.DataFrame):
    print("\n── Missing values ───────────────────────────")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() else "  None 🎉")
    print(f"\n── Readmission rate: {df['readmitted_30days'].mean()*100:.1f}%")
    print(f"── Class balance: {df['readmitted_30days'].value_counts().to_dict()}")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()

    # Clip lab values to realistic ranges
    df["hba1c"]      = df["hba1c"].clip(4.0, 16.0)
    df["creatinine"] = df["creatinine"].clip(0.4, 8.0)
    df["hemoglobin"] = df["hemoglobin"].clip(5.0, 18.0)
    df["sodium"]     = df["sodium"].clip(120.0, 155.0)
    df["bmi"]        = df["bmi"].clip(15.0, 55.0)

    # Fill any missing numerics with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill missing categoricals
    cat_cols = df.select_dtypes(include="object").columns
    df[cat_cols] = df[cat_cols].fillna("Unknown")

    print(f"\n✅  After cleaning: {df.shape}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Risk score (composite)
    df["risk_score"] = (
        (df["num_prior_admissions"] * 2) +
        (df["num_comorbidities"] * 1.5) +
        (df["num_er_visits_last_year"] * 1.5) +
        (df["length_of_stay"] > 7).astype(int) * 2 +
        (df["age"] >= 65).astype(int) * 2 +
        (df["hba1c"] > 9).astype(int) +
        (df["creatinine"] > 2.0).astype(int) * 2 +
        (df["hemoglobin"] < 10).astype(int)
    )

    # Age groups
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 30, 45, 60, 75, 100],
        labels=["18-30", "31-45", "46-60", "61-75", "75+"]
    ).astype(str)

    # Lab abnormality flags
    df["high_hba1c"]      = (df["hba1c"] > 9).astype(int)
    df["high_creatinine"] = (df["creatinine"] > 2.0).astype(int)
    df["low_hemoglobin"]  = (df["hemoglobin"] < 10).astype(int)
    df["low_sodium"]      = (df["sodium"] < 135).astype(int)

    # Polypharmacy flag
    df["polypharmacy"] = (df["num_medications"] >= 5).astype(int)

    # High utilizer
    df["high_utilizer"] = (
        (df["num_prior_admissions"] >= 3) |
        (df["num_er_visits_last_year"] >= 3)
    ).astype(int)

    print("\n🔧  Engineered: risk_score, age_group, lab flags, polypharmacy, high_utilizer")
    return df


def encode(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    encoders = {}

    cat_cols = ["gender", "race", "insurance", "admission_type",
                "primary_diagnosis", "discharge_to", "age_group"]

    for col in cat_cols:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    joblib.dump(encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
    print(f"✅  Encoded {len(cat_cols)} categorical columns")
    return df, encoders


def split_and_scale(df: pd.DataFrame):
    drop_cols = ["patient_id", "gender", "race", "insurance", "admission_type",
                 "primary_diagnosis", "discharge_to", "age_group"]
    feature_cols = [c for c in df.columns if c not in drop_cols + ["readmitted_30days"]]

    X = df[feature_cols]
    y = df["readmitted_30days"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
    X_test_sc  = pd.DataFrame(scaler.transform(X_test),      columns=feature_cols)

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.pkl"))

    train_df = X_train_sc.copy(); train_df["readmitted_30days"] = y_train.values
    test_df  = X_test_sc.copy();  test_df["readmitted_30days"]  = y_test.values

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH,   index=False)

    print(f"\n📊  Train: {len(train_df):,}  |  Test: {len(test_df):,}")
    print(f"    Features used: {len(feature_cols)}")
    print(f"    Feature list: {feature_cols}")
    return train_df, test_df


def main():
    print("=" * 55)
    print("  HEALTHCARE DATA — PREPROCESSING PIPELINE")
    print("=" * 55)

    df = load(RAW_PATH)
    inspect(df)
    df = clean(df)
    df = engineer_features(df)
    df, _ = encode(df)
    df.to_csv(PROC_PATH, index=False)
    print(f"\n💾  Processed data → {PROC_PATH}")
    split_and_scale(df)

    print("\n✅  Preprocessing complete!")


if __name__ == "__main__":
    main()
