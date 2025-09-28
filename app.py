import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -------------------------------
# Title & Description
# -------------------------------
st.title("🏠 House Price Prediction Web App")
st.write("This app analyzes housing data, visualizes trends, and predicts house prices using Linear Regression.")

# -------------------------------
# File Upload
# -------------------------------
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Data uploaded successfully!")

    # Show preview
    st.subheader("Data Preview")
    st.write(df.head())

    # -------------------------------
    # Exploratory Data Analysis
    # -------------------------------
    st.subheader("Exploratory Data Analysis")

    # Scatter plot (Location Score vs Price colored by Bedrooms)
    st.write("### Location Score vs Price (Colored by Bedrooms)")
    fig, ax = plt.subplots(figsize=(10, 5))
    for b in df['Bedrooms'].unique():
        subset = df[df['Bedrooms'] == b]
        ax.scatter(subset['Location_Score'], subset['Price'], label=f"{b} Bedrooms", alpha=0.6)
    ax.set_xlabel("Location Score")
    ax.set_ylabel("Price")
    ax.set_title("Location Score vs Price (Colored by Bedrooms)")
    ax.legend(title="Bedrooms")
    ax.grid(True, linestyle="--", alpha=0.5)
    st.pyplot(fig)

    # KDE Plot (Area vs Price)
    st.write("### KDE Plot of Area vs Price")
    df_sample = df.sample(n=min(1000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.kdeplot(
        data=df_sample,
        x="Area_sqft",
        y="Price",
        fill=True,
        cmap="viridis",
        thresh=0.05,
        levels=50,
        ax=ax
    )
    ax.set_title("KDE Plot of Area (sqft) vs Price")
    ax.set_xlabel("Area (sqft)")
    ax.set_ylabel("Price")
    st.pyplot(fig)

    # Bar chart (Average Price by Bedrooms)
    st.write("### Average Price by Number of Bedrooms")
    avg_price = df.groupby("Bedrooms")["Price"].mean()
    fig, ax = plt.subplots(figsize=(8, 6))
    avg_price.plot(kind="bar", color="skyblue", ax=ax)
    ax.set_title("Average House Price by Bedrooms")
    ax.set_xlabel("Number of Bedrooms")
    ax.set_ylabel("Average Price")
    st.pyplot(fig)

    # -------------------------------
    # Model Training
    # -------------------------------
    st.subheader("Model Training")

    X = df[['Bedrooms', 'Area_sqft', 'Location_Score']]
    y = df['Price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Evaluation
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
    st.write(f"**R² Score:** {r2:.2f}")

    # -------------------------------
    # Save model
    # -------------------------------
    with open("linear_model.pkl", "wb") as f:
        pickle.dump(model, f)
    st.info("Model saved as `linear_model.pkl`")

    # -------------------------------
    # Prediction Section
    # -------------------------------
    st.subheader("Predict House Price")
    bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
    area = st.number_input("Area (sqft)", min_value=500, max_value=10000, value=1500)
    location_score = st.slider("Location Score", min_value=1, max_value=10, value=5)

    if st.button("Predict"):
        input_data = np.array([[bedrooms, area, location_score]])
        prediction = model.predict(input_data)[0]
        st.success(f"🏡 Predicted House Price: **${prediction:,.2f}**")

else:
    st.warning("⚠️ Please upload a dataset (CSV) to continue.")
