



import streamlit as st
st.write("Invoice Intelligence Dashboard")

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/random_forest.pkl")

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/final_dataset.csv")

st.set_page_config(page_title="Invoice Intelligence", layout="wide")

st.title("📊 Invoice Intelligence Dashboard")
st.write("AI Powered Invoice Prediction System")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Enter Invoice Details")

customer = st.sidebar.number_input("Customer Name (Encoded)", min_value=0)

product = st.sidebar.number_input("Product (Encoded)", min_value=0)

category = st.sidebar.number_input("Category (Encoded)", min_value=0)

quantity = st.sidebar.number_input("Quantity", min_value=1)

price = st.sidebar.number_input("Price", min_value=0)

discount = st.sidebar.number_input("Discount", min_value=0)

gst = st.sidebar.number_input("GST", value=18)

payment_method = st.sidebar.number_input("Payment Method", min_value=0)

payment_status = st.sidebar.number_input("Payment Status", min_value=0)

year = st.sidebar.number_input("Year", value=2026)

month = st.sidebar.number_input("Month", value=6)

day = st.sidebar.number_input("Day", value=1)

# -----------------------------
# Prediction
# -----------------------------
if st.sidebar.button("Predict Invoice Amount"):

    data = pd.DataFrame({
        "Customer_Name":[customer],
        "Product":[product],
        "Category":[category],
        "Quantity":[quantity],
        "Price":[price],
        "Discount":[discount],
        "GST":[gst],
        "Payment_Method":[payment_method],
        "Payment_Status":[payment_status],
        "Year":[year],
        "Month":[month],
        "Day":[day]
    })

    prediction = model.predict(data)

    st.success(f"Predicted Total Amount : ₹ {prediction[0]:,.2f}")

# -----------------------------
# Dataset Preview
# -----------------------------
st.subheader("Dataset Preview")

st.dataframe(df.head())

# -----------------------------
# Revenue by Category
# -----------------------------
st.subheader("Revenue by Category")

fig, ax = plt.subplots()

df.groupby("Category")["Total_Amount"].sum().plot(kind="bar", ax=ax)

st.pyplot(fig)

# -----------------------------
# Monthly Revenue
# -----------------------------
st.subheader("Monthly Revenue")

fig, ax = plt.subplots()

df.groupby("Month")["Total_Amount"].sum().plot(marker="o", ax=ax)

st.pyplot(fig)