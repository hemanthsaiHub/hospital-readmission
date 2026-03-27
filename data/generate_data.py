"""
generate_data.py
Generates a realistic synthetic hospital patient dataset for readmission prediction.
Run: python data/generate_data.py
"""

import pandas as pd
import numpy as np
import os
import random

random.seed(42)
np.random.seed(42)

NUM_PATIENTS = 8000
OUTPUT_PATH  = os.path.join(os.path.dirname(__file__), "patient_data.csv")

# ── Reference Data ────────────────────────────────────────────────────────────
DIAGNOSES = [
    "Diabetes", "Heart Failure", "Pneumonia", "COPD",
    "Hypertension", "Kidney Disease", "Sepsis", "Stroke",
    "Asthma", "Anemia"
]

MEDICATIONS = [
    "Insulin", "Metformin", "Lisinopril", "Atorvastatin",
    "Amlodipine", "Metoprolol", "Furosemide", "Warfarin",
    "Aspirin", "Omeprazole"
]

DISCHARGE_TO = [
    "Home", "Home with Care", "Skilled Nursing Facility",
    "Rehabilitation", "Another Hospital"
]

ADMISSION_TYPES = ["Emergency", "Urgent", "Elective"]
INSURANCE       = ["Medicare", "Medicaid", "Private", "Uninsured"]
RACE            = ["White", "Black", "Hispanic", "Asian", "Other"]
GENDER          = ["Male", "Female"]


def readmission_probability(row: dict) -> float:
    """Domain-driven readmission probability based on risk factors."""
    prob = 0.15  # base rate

    # Age risk
    if row["age"] >= 75:      prob += 0.18
    elif row["age"] >= 60:    prob += 0.10
    elif row["age"] >= 45:    prob += 0.05

    # Diagnosis risk
    high_risk_dx = ["Heart Failure", "Sepsis", "Kidney Disease", "COPD"]
    if row["primary_diagnosis"] in high_risk_dx: prob += 0.20

    # Prior admissions
    prob += row["num_prior_admissions"] * 0.06

    # Long stay suggests severity
    if row["length_of_stay"] > 10:  prob += 0.10
    elif row["length_of_stay"] > 6: prob += 0.05

    # Comorbidities
    prob += row["num_comorbidities"] * 0.04

    # Discharge destination
    if row["discharge_to"] in ["Home", "Uninsured"]:     prob += 0.08
    if row["discharge_to"] == "Skilled Nursing Facility": prob -= 0.05

    # Insurance
    if row["insurance"] == "Uninsured":  prob += 0.10
    if row["insurance"] == "Medicaid":   prob += 0.05

    # Labs
    if row["hba1c"] > 9:            prob += 0.08
    if row["creatinine"] > 2.0:     prob += 0.10
    if row["hemoglobin"] < 10:      prob += 0.07
    if row["sodium"] < 135:         prob += 0.06

    # ER visits recently
    prob += row["num_er_visits_last_year"] * 0.05

    return min(max(prob, 0.02), 0.95)


def generate_patient(i: int) -> dict:
    age    = int(np.random.choice(
        range(18, 95),
        p=np.array([1 if x < 40 else 3 if x < 60 else 5 if x < 75 else 4
                    for x in range(18, 95)], dtype=float) /
          sum([1 if x < 40 else 3 if x < 60 else 5 if x < 75 else 4
               for x in range(18, 95)])
    ))
    gender = random.choice(GENDER)
    dx     = random.choice(DIAGNOSES)

    num_comorbidities    = int(np.random.poisson(1.5))
    num_prior_admissions = int(np.random.poisson(1.2))
    num_er_visits        = int(np.random.poisson(0.8))
    length_of_stay       = max(1, int(np.random.exponential(5)))
    num_medications      = random.randint(1, 10)
    num_procedures       = random.randint(0, 6)

    # Lab values (realistic ranges with some abnormals)
    hba1c       = round(np.random.normal(7.5, 2.0), 1)
    creatinine  = round(abs(np.random.normal(1.2, 0.8)), 2)
    hemoglobin  = round(np.random.normal(12.5, 2.5), 1)
    sodium      = round(np.random.normal(138, 5), 1)
    bmi         = round(np.random.normal(28, 6), 1)

    row = {
        "patient_id":             f"PAT-{i+1:05d}",
        "age":                    age,
        "gender":                 gender,
        "race":                   random.choice(RACE),
        "insurance":              random.choice(INSURANCE),
        "admission_type":         random.choice(ADMISSION_TYPES),
        "primary_diagnosis":      dx,
        "num_comorbidities":      num_comorbidities,
        "num_prior_admissions":   num_prior_admissions,
        "num_er_visits_last_year":num_er_visits,
        "length_of_stay":         length_of_stay,
        "num_medications":        num_medications,
        "num_procedures":         num_procedures,
        "discharge_to":           random.choice(DISCHARGE_TO),
        "hba1c":                  max(4.0, min(hba1c, 16.0)),
        "creatinine":             max(0.4, min(creatinine, 8.0)),
        "hemoglobin":             max(5.0, min(hemoglobin, 18.0)),
        "sodium":                 max(120.0, min(sodium, 155.0)),
        "bmi":                    max(15.0, min(bmi, 55.0)),
    }

    prob = readmission_probability(row)
    row["readmitted_30days"] = int(random.random() < prob)
    return row


def main():
    print("🔄  Generating patient dataset …")
    records = [generate_patient(i) for i in range(NUM_PATIENTS)]
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_PATH, index=False)

    readmit_rate = df["readmitted_30days"].mean() * 100
    print(f"✅  Saved → {OUTPUT_PATH}")
    print(f"    Patients  : {len(df):,}")
    print(f"    Features  : {df.shape[1]}")
    print(f"    Readmission rate: {readmit_rate:.1f}%")


if __name__ == "__main__":
    main()
