# 📉 Customer Churn Prediction

## Overview
End-to-end machine learning project predicting customer churn
using the Telco Customer Churn dataset from Kaggle.

## Dataset
- **Source:** Kaggle - Telco Customer Churn
- **Link:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **File:** WA_Fn-UseC_-Telco-Customer-Churn.csv
- **Rows:** 7,043 customers
- **Columns:** 21 features
- **Target:** Churn (Yes/No)

## Tools & Technologies
- Python / Jupyter — data analysis & modeling
- Scikit-learn — Logistic Regression & Random Forest
- Streamlit — interactive web application
- Pandas, NumPy, Matplotlib, Seaborn

## Project Structure
customer_churn/
├── notebooks/
│   └── customer_churn.ipynb
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── outputs/
├── models/
│   ├── churn_model.pkl
│   └── scaler.pkl
├── app.py
├── requirements.txt
└── README.md

## How to Run

### Jupyter Notebook
conda activate customer_churn
jupyter notebook notebooks/customer_churn.ipynb

### Streamlit App
conda activate customer_churn
streamlit run app.py

## Results
- Random Forest Accuracy: ~80%
- ROC-AUC Score: ~85%
- Key churn drivers: Contract type, Monthly charges, Tenure
```
