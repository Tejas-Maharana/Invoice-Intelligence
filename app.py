import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="Invoice Intelligence",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------

model = joblib.load("models/random_forest.pkl")

# -----------------------------
# Load Encoded Dataset
# -----------------------------

df = pd.read_csv("data/final_dataset.csv")

# -----------------------------
# Load Original Dataset
# -----------------------------

raw_df = pd.read_csv("data/invoices.csv")

# -----------------------------
# Header
# -----------------------------

st.title("📊 Invoice Intelligence Dashboard")
st.write("AI Powered Invoice Prediction System")

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.header("Enter Invoice Details")

# ============================================================
# CUSTOMER
# ============================================================

customer_names = sorted(
    raw_df["Customer_Name"].dropna().astype(str).unique()
)

customer_text = st.sidebar.selectbox(
    "Customer Name",
    customer_names
)

# LabelEncoder-style mapping used by the trained dataset
customer_encoding = {
    name: index
    for index, name in enumerate(customer_names)
}

customer = customer_encoding[customer_text]

# ============================================================
# PRODUCT
# ============================================================

product_names = sorted(
    raw_df["Product"].dropna().astype(str).unique()
)

product_text = st.sidebar.selectbox(
    "Product",
    product_names
)

product_encoding = {
    name: index
    for index, name in enumerate(product_names)
}

product = product_encoding[product_text]

# ============================================================
# CATEGORY
# ============================================================

category_names = sorted(
    raw_df["Category"].dropna().astype(str).unique()
)

category_text = st.sidebar.selectbox(
    "Category",
    category_names
)

category_encoding = {
    name: index
    for index, name in enumerate(category_names)
}

category = category_encoding[category_text]

# ============================================================
# QUANTITY
# ============================================================

quantity = st.sidebar.number_input(
    "Quantity",
    min_value=1,
    value=1,
    step=1
)

# ============================================================
# PRICE
# ============================================================

price = st.sidebar.number_input(
    "Price",
    min_value=0.0,
    value=0.0,
    step=100.0
)

# ============================================================
# DISCOUNT
# ============================================================

discount = st.sidebar.number_input(
    "Discount",
    min_value=0.0,
    value=0.0,
    step=10.0
)

# ============================================================
# GST
# ============================================================

gst = st.sidebar.number_input(
    "GST",
    min_value=0.0,
    value=18.0,
    step=1.0
)

# ============================================================
# PAYMENT METHOD
# ============================================================

payment_methods = sorted(
    raw_df["Payment_Method"].dropna().astype(str).unique()
)

payment_method_text = st.sidebar.selectbox(
    "Payment Method",
    payment_methods
)

payment_method_encoding = {
    name: index
    for index, name in enumerate(payment_methods)
}

payment_method = payment_method_encoding[payment_method_text]

# ============================================================
# PAYMENT STATUS
# ============================================================

payment_statuses = sorted(
    raw_df["Payment_Status"].dropna().astype(str).unique()
)

payment_status_text = st.sidebar.selectbox(
    "Payment Status",
    payment_statuses
)

payment_status_encoding = {
    name: index
    for index, name in enumerate(payment_statuses)
}

payment_status = payment_status_encoding[payment_status_text]

# ============================================================
# DATE
# ============================================================

year = st.sidebar.number_input(
    "Year",
    value=2026,
    step=1
)

month = st.sidebar.number_input(
    "Month",
    min_value=1,
    max_value=12,
    value=6,
    step=1
)

day = st.sidebar.number_input(
    "Day",
    min_value=1,
    max_value=31,
    value=1,
    step=1
)

# ============================================================
# PREDICTION
# ============================================================

if st.sidebar.button("Predict Invoice Amount"):

    data = pd.DataFrame({
        "Customer_Name": [customer],
        "Product": [product],
        "Category": [category],
        "Quantity": [quantity],
        "Price": [price],
        "Discount": [discount],
        "GST": [gst],
        "Payment_Method": [payment_method],
        "Payment_Status": [payment_status],
        "Year": [year],
        "Month": [month],
        "Day": [day]
    })

    try:

        prediction = model.predict(data)

        st.success(
            f"Predicted Total Amount : ₹ {prediction[0]:,.2f}"
        )

        st.info(
            f"Customer: {customer_text}  |  "
            f"Product: {product_text}  |  "
            f"Category: {category_text}"
        )

        st.info(
            f"Payment Method: {payment_method_text}  |  "
            f"Payment Status: {payment_status_text}"
        )

    except Exception as e:

        st.error("Prediction failed.")
        st.exception(e)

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

df.groupby("Category")["Total_Amount"].sum().plot(
    kind="bar",
    ax=ax
)

ax.set_xlabel("Category")
ax.set_ylabel("Revenue")

st.pyplot(fig)

# -----------------------------
# Monthly Revenue
# -----------------------------

st.subheader("Monthly Revenue")

fig, ax = plt.subplots()

df.groupby("Month")["Total_Amount"].sum().plot(
    marker="o",
    ax=ax
)

ax.set_xlabel("Month")
ax.set_ylabel("Revenue")

st.pyplot(fig)
