# 🏥 Hospital Readmission Risk Analysis

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/ScikitLearn-1.4+-orange?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

An end-to-end healthcare data analytics project that predicts which patients are likely
to be readmitted within 30 days of hospital discharge using machine learning.

---

## 🎯 Project Objectives
- Analyze patient demographics, diagnoses, and hospital visit patterns
- Build a classification model to predict 30-day readmission risk
- Visualize feature importance and model performance metrics
- Deploy an interactive risk assessment dashboard

---

## 📁 Project Structure
```
hospital_readmission/
│
├── data/
│   └── generate_data.py          # Generates synthetic patient dataset
│
├── scripts/
│   ├── data_preprocessing.py     # Cleaning, encoding, feature engineering
│   ├── model_training.py         # Train & evaluate ML models
│   └── visualizations.py         # EDA & model performance charts
│
├── models/
│   └── readmission_model.pkl     # Saved trained model
│
├── dashboard/
│   └── app.py                    # Streamlit risk assessment dashboard
│
├── outputs/                      # Charts and reports
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack
| Tool | Purpose |
|---|---|
| Python 3.12 | Core language |
| Pandas & NumPy | Data processing |
| Scikit-learn | ML models (Random Forest, Logistic Regression) |
| Matplotlib & Seaborn | Static visualizations |
| Plotly | Interactive charts |
| Streamlit | Dashboard |

---

## 🚀 How to Run
```bash
pip install -r requirements.txt
python data/generate_data.py
python scripts/data_preprocessing.py
python scripts/model_training.py
python scripts/visualizations.py
streamlit run dashboard/app.py
```

---

## 👤 Author
**Hemanth Sai**
- GitHub: [@hemanthsaiHub](https://github.com/hemanthsaiHub)
- Email: hemanthsai.dev@gmail.com
