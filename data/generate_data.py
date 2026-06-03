"""
Generates a synthetic diabetes readmission dataset modeled after the
UCI 'Diabetes 130-US hospitals' dataset (Strack et al., 2014).
~10,000 patient encounters with realistic feature distributions.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 10000

df = pd.DataFrame({
    "encounter_id": np.arange(100000, 100000 + N),
    "patient_id": np.random.randint(10000, 50000, N),
    "race": np.random.choice(
        ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"],
        N, p=[0.75, 0.18, 0.04, 0.02, 0.01]
    ),
    "gender": np.random.choice(["Male", "Female"], N, p=[0.46, 0.54]),
    "age": np.random.choice(
        ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
         "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"],
        N, p=[0.005, 0.01, 0.02, 0.04, 0.10, 0.17, 0.22, 0.26, 0.15, 0.025]
    ),
    "time_in_hospital": np.random.randint(1, 15, N),
    "num_lab_procedures": np.random.randint(1, 132, N),
    "num_procedures": np.random.randint(0, 7, N),
    "num_medications": np.random.randint(1, 81, N),
    "number_outpatient": np.random.poisson(0.4, N),
    "number_emergency": np.random.poisson(0.2, N),
    "number_inpatient": np.random.poisson(0.6, N),
    "number_diagnoses": np.random.randint(1, 17, N),
    "max_glu_serum": np.random.choice(["None", "Norm", ">200", ">300"], N, p=[0.94, 0.03, 0.02, 0.01]),
    "A1Cresult": np.random.choice(["None", "Norm", ">7", ">8"], N, p=[0.83, 0.05, 0.04, 0.08]),
    "insulin": np.random.choice(["No", "Down", "Steady", "Up"], N, p=[0.46, 0.12, 0.30, 0.12]),
    "change": np.random.choice(["No", "Ch"], N, p=[0.54, 0.46]),
    "diabetesMed": np.random.choice(["No", "Yes"], N, p=[0.23, 0.77]),
})

# Generate target with realistic relationships
logit = (
    -2.5
    + 0.08 * df["time_in_hospital"]
    + 0.25 * df["number_inpatient"]
    + 0.15 * df["number_emergency"]
    + 0.05 * df["number_diagnoses"]
    + 0.4 * (df["A1Cresult"].isin([">7", ">8"]).astype(int))
    + 0.3 * (df["insulin"] == "Up").astype(int)
    + 0.2 * df["age"].isin(["[70-80)", "[80-90)", "[90-100)"]).astype(int)
    + np.random.normal(0, 0.5, N)
)
prob = 1 / (1 + np.exp(-logit))
df["readmitted"] = np.where(prob > 0.5, "<30",
                    np.where(prob > 0.3, ">30", "NO"))

# Add some missing values to feel realistic
df.loc[df.sample(frac=0.022).index, "race"] = "?"
df.loc[df.sample(frac=0.005).index, "gender"] = "Unknown"

df.to_csv("/home/claude/analytics_projects/healthcare_readmission/data/diabetes_readmission.csv", index=False)
print(f"Generated {len(df)} records")
print(df["readmitted"].value_counts())
