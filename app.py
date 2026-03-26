# ============================================
# Customer Churn Prediction - Streamlit App
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import LabelEncoder

# --- Page Config ---
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)

st.title("📉 Customer Churn Prediction App")
st.markdown("**Dataset:** Telco Customer Churn | **Model:** Random Forest")

# --- Load Data ---
@st.cache_data
def load_data():
    df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df.drop('customerID', axis=1, inplace=True)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df

# --- Load Model ---
@st.cache_resource
def load_model():
    model    = joblib.load("models/churn_model.pkl")
    scaler   = joblib.load("models/scaler.pkl")
    features = joblib.load("models/feature_names.pkl")
    return model, scaler, features

df                    = load_data()
model, scaler, feature_names = load_model()

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 EDA", "📈 Statistics", "🤖 Predict"])

# ============================================
# TAB 1 - OVERVIEW
# ============================================
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers",  f"{len(df):,}")
    col2.metric("Churned",          f"{int(df['Churn'].sum()):,}")
    col3.metric("Churn Rate",       f"{df['Churn'].mean()*100:.1f}%")
    col4.metric("Features",         f"{len(df.columns)-1}")

    st.markdown("---")
    st.subheader("📋 Raw Data Sample")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("---")
    st.subheader("📋 Data Types & Missing Values")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Data Types**")
        st.dataframe(df.dtypes.astype(str).rename("Type"),
                     use_container_width=True)
    with col2:
        st.write("**Missing Values**")
        st.dataframe(df.isnull().sum().rename("Missing"),
                     use_container_width=True)

# ============================================
# TAB 2 - EDA
# ============================================
with tab2:
    st.subheader("📈 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        churn_counts = df['Churn'].value_counts()
        ax.pie(churn_counts, labels=['No Churn', 'Churn'],
               autopct='%1.1f%%', colors=['steelblue', 'tomato'])
        ax.set_title('Churn Distribution')
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        contract_churn = df.groupby('Contract')['Churn'].mean()
        ax.bar(contract_churn.index, contract_churn.values,
               color=['steelblue', 'orange', 'tomato'])
        ax.set_title('Churn Rate by Contract Type')
        ax.set_ylabel('Churn Rate')
        ax.grid(axis='y')
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df[df['Churn']==0]['MonthlyCharges'],
                bins=30, alpha=0.6, color='steelblue', label='No Churn')
        ax.hist(df[df['Churn']==1]['MonthlyCharges'],
                bins=30, alpha=0.6, color='tomato', label='Churn')
        ax.set_title('Monthly Charges by Churn')
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

    with col4:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df[df['Churn']==0]['tenure'],
                bins=30, alpha=0.6, color='steelblue', label='No Churn')
        ax.hist(df[df['Churn']==1]['tenure'],
                bins=30, alpha=0.6, color='tomato', label='Churn')
        ax.set_title('Tenure by Churn')
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

# ============================================
# TAB 3 - STATISTICS
# ============================================
with tab3:
    st.subheader("📈 Statistical Analysis")

    # Numerical Stats
    st.markdown("#### Numerical Features")
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    st.dataframe(df[num_cols].describe().round(2),
                 use_container_width=True)

    st.markdown("#### Stats by Churn")
    for col in num_cols:
        stats = df.groupby('Churn')[col].agg(
            ['mean','median','std','min','max']).round(2)
        stats.index = ['No Churn', 'Churn']
        st.write(f"**{col}**")
        st.dataframe(stats, use_container_width=True)

    st.markdown("---")

    # Statistical Visualization
    st.markdown("#### Churn Rate by Category")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Gender
    gender_churn = df.groupby('gender')['Churn'].mean() * 100
    axes[0,0].bar(gender_churn.index, gender_churn.values,
                  color=['steelblue', 'tomato'])
    axes[0,0].set_title('Churn Rate by Gender')
    axes[0,0].set_ylabel('Churn Rate (%)')
    axes[0,0].grid(axis='y')
    for i, v in enumerate(gender_churn.values):
        axes[0,0].text(i, v+0.5, f'{v:.1f}%', ha='center', fontweight='bold')

    # Senior Citizen
    senior_churn = df.groupby('SeniorCitizen')['Churn'].mean() * 100
    axes[0,1].bar(['Non-Senior', 'Senior'], senior_churn.values,
                  color=['steelblue', 'tomato'])
    axes[0,1].set_title('Churn Rate by Senior Citizen')
    axes[0,1].set_ylabel('Churn Rate (%)')
    axes[0,1].grid(axis='y')
    for i, v in enumerate(senior_churn.values):
        axes[0,1].text(i, v+0.5, f'{v:.1f}%', ha='center', fontweight='bold')

    # Internet Service
    internet_churn = df.groupby('InternetService')['Churn'].mean() * 100
    axes[0,2].bar(internet_churn.index, internet_churn.values,
                  color=['steelblue', 'orange', 'tomato'])
    axes[0,2].set_title('Churn Rate by Internet Service')
    axes[0,2].set_ylabel('Churn Rate (%)')
    axes[0,2].grid(axis='y')
    for i, v in enumerate(internet_churn.values):
        axes[0,2].text(i, v+0.5, f'{v:.1f}%', ha='center', fontweight='bold')

    # Tenure Boxplot
    axes[1,0].boxplot([df[df['Churn']==0]['tenure'],
                       df[df['Churn']==1]['tenure']],
                      labels=['No Churn', 'Churn'],
                      patch_artist=True,
                      boxprops=dict(facecolor='steelblue', alpha=0.6))
    axes[1,0].set_title('Tenure Distribution by Churn')
    axes[1,0].set_ylabel('Tenure (Months)')
    axes[1,0].grid(True)

    # Monthly Charges Boxplot
    axes[1,1].boxplot([df[df['Churn']==0]['MonthlyCharges'],
                       df[df['Churn']==1]['MonthlyCharges']],
                      labels=['No Churn', 'Churn'],
                      patch_artist=True,
                      boxprops=dict(facecolor='tomato', alpha=0.6))
    axes[1,1].set_title('Monthly Charges by Churn')
    axes[1,1].set_ylabel('Monthly Charges ($)')
    axes[1,1].grid(True)

    # Payment Method
    payment_churn = df.groupby('PaymentMethod')['Churn'].mean() * 100
    axes[1,2].barh(payment_churn.index, payment_churn.values,
                   color='steelblue')
    axes[1,2].set_title('Churn Rate by Payment Method')
    axes[1,2].set_xlabel('Churn Rate (%)')
    axes[1,2].grid(axis='x')
    for i, v in enumerate(payment_churn.values):
        axes[1,2].text(v+0.3, i, f'{v:.1f}%', va='center', fontweight='bold')

    plt.tight_layout()
    st.pyplot(fig)

# ============================================
# TAB 4 - PREDICT
# ============================================
with tab4:
    st.subheader("🤖 Predict Customer Churn")
    st.markdown("Fill in the customer details below:")

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure          = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.slider("Monthly Charges ($)", 0, 120, 65)
        total_charges   = st.slider("Total Charges ($)", 0, 9000, 1000)

    with col2:
        contract     = st.selectbox("Contract",
                        ["Month-to-month", "One year", "Two year"])
        internet_svc = st.selectbox("Internet Service",
                        ["DSL", "Fiber optic", "No"])
        payment      = st.selectbox("Payment Method", [
                        "Electronic check", "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"])

    with col3:
        senior     = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner    = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    if st.button("🔮 Predict Churn", type="primary"):
        input_data = pd.DataFrame([{
            'gender':           0,
            'SeniorCitizen':    1 if senior == "Yes" else 0,
            'Partner':          1 if partner == "Yes" else 0,
            'Dependents':       1 if dependents == "Yes" else 0,
            'tenure':           tenure,
            'PhoneService':     1,
            'MultipleLines':    0,
            'InternetService':  ['DSL','Fiber optic','No'].index(internet_svc),
            'OnlineSecurity':   0,
            'OnlineBackup':     0,
            'DeviceProtection': 0,
            'TechSupport':      0,
            'StreamingTV':      0,
            'StreamingMovies':  0,
            'Contract':         ['Month-to-month','One year','Two year'].index(contract),
            'PaperlessBilling': 1,
            'PaymentMethod':    ['Electronic check','Mailed check',
                                 'Bank transfer (automatic)',
                                 'Credit card (automatic)'].index(payment),
            'MonthlyCharges':   monthly_charges,
            'TotalCharges':     total_charges
        }])

        input_scaled = scaler.transform(input_data)
        prediction   = model.predict(input_scaled)[0]
        probability  = model.predict_proba(input_scaled)[0][1]

        st.markdown("---")
        if prediction == 1:
            st.error(f"⚠️ This customer is **LIKELY TO CHURN** — Probability: {probability*100:.1f}%")
        else:
            st.success(f"✅ This customer is **NOT LIKELY TO CHURN** — Probability: {probability*100:.1f}%")

        st.progress(float(probability))

        # Show input summary
        st.markdown("#### 📋 Input Summary")
        st.dataframe(input_data, use_container_width=True)
