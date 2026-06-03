# Healthcare Analytics: Hospital Readmission Prediction for Diabetes Patients

End-to-end machine learning project to predict 30-day hospital readmission risk for diabetes patients, enabling targeted interventions and reduced healthcare costs.

## 📌 Overview

Hospital readmissions cost the US healthcare system **over $26 billion annually**. This project builds a predictive ML pipeline that identifies high-risk patients at discharge, supporting clinical decision-making and care planning.

## 📊 Dataset

- **Source:** Synthetic dataset modeled after the UCI *Diabetes 130-US hospitals* dataset (Strack et al., 2014)
- **Size:** 10,000 patient encounters
- **Target:** Readmission within 30 days (binary classification)
- **Features:** Demographics, hospital stay metrics, lab results (A1C, glucose), medication changes, prior visits

## 🛠 Tech Stack

- **Language:** Python 3.10+
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- **Environment:** Jupyter Notebook

## 📁 Folder Structure

```
healthcare_readmission/
├── data/
│   ├── generate_data.py          # Reproducible dataset generator
│   └── diabetes_readmission.csv  # Generated dataset
├── notebooks/
│   └── healthcare_readmission_analysis.ipynb
├── outputs/                       # Generated charts (PNG)
├── requirements.txt
└── README.md
```

## 🔬 Pipeline

1. **Data Loading & Exploration** — Understand schema, distributions, target imbalance
2. **Data Cleaning** — Handle missing values, drop IDs, binary target encoding
3. **EDA** — Readmission patterns by age, A1C, insulin changes, time in hospital
4. **Feature Engineering** — Age midpoints, total prior visits, medication intensity
5. **Modeling** — Logistic Regression, Random Forest, Gradient Boosting (with class balancing)
6. **Evaluation** — ROC AUC, confusion matrix, classification report
7. **Business Insights** — Feature importance, intervention recommendations

## 📈 Key Findings

- **Top risk drivers:** Prior inpatient visits, number of diagnoses, time in hospital, age
- **High-risk segment:** Patients aged 70+ with A1C >7 and multiple inpatient visits show ~2× the average readmission rate
- **Best model:** Gradient Boosting (ROC AUC ~0.75)

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# (Optional) Regenerate the dataset
cd data && python generate_data.py && cd ..

# Launch Jupyter
jupyter notebook notebooks/healthcare_readmission_analysis.ipynb
```

## 💡 Business Recommendations

1. **Enhanced discharge planning** for high-risk patients
2. **48-hour follow-up calls** post-discharge
3. **Medication reconciliation** programs for patients with insulin changes
4. **EHR integration** — flag high-risk patients at discharge

## 📝 License

MIT — feel free to use and adapt.
