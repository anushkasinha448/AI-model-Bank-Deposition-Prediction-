import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

st.set_page_config(page_title="Deposit Prediction Dashboard", layout="wide")

st.title("🏦 Bank Term Deposit Prediction Dashboard")



df = pd.read_csv(r"bank.csv")

# Convert target variable
df["deposit"] = df["deposit"].map({"no":0,"yes":1})

# Encode categorical variables
df_encoded = pd.get_dummies(df, drop_first=True)

# Features & target
X = df_encoded.drop("deposit", axis=1)
y = df_encoded["deposit"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

# -------------------------------
# Model Performance
# -------------------------------

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", f"{accuracy*100:.2f}%")
col2.metric("Precision", f"{precision*100:.2f}%")
col3.metric("Recall", f"{recall*100:.2f}%")






# -------------------------------
# Prediction Section
# -------------------------------

st.subheader("🔮 Predict Customer Subscription")

# User Inputs
age = st.number_input("Age",18,100,30)
balance = st.number_input("Balance",value=1000)
duration = st.number_input("Call Duration (seconds)",value=200)
campaign = st.number_input("Campaign Contacts",value=1)

housing = st.selectbox("Housing Loan",["yes","no"])
loan = st.selectbox("Personal Loan",["yes","no"])
marital = st.selectbox("Marital Status",["single","married","divorced"])
education = st.selectbox("Education",["primary","secondary","tertiary"])

# Create input dictionary
input_data = {
    "age":age,
    "balance":balance,
    "duration":duration,
    "campaign":campaign,
    "housing":housing,
    "loan":loan,
    "marital":marital,
    "education":education
}

input_df = pd.DataFrame([input_data])

# Encode input same as training
input_encoded = pd.get_dummies(input_df)

# Match training columns
input_encoded = input_encoded.reindex(columns=X.columns, fill_value=0)

# Prediction
if st.button("Predict"):

    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    if prediction == 1:
        st.success("✅ Customer WILL  Deposit")
        st.info(f"Probability: {probability:.2%}")

    else:
        st.error("❌ Customer will NOT Deposit")
        st.info(f"Probability: {probability:.2%}")