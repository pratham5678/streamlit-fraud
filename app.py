import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

# --- PAGE CONFIG ---
st.set_page_config(page_title="Online Fraud Detection", layout="wide")

# --- APP TITLE ---
st.title("💳 Online Fraud Detection System using Decision Tree")
st.write("This interactive app analyzes online transactions and predicts whether a transaction is fraudulent or not.")

# --- UPLOAD DATASET ---
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV file)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    # normalize column names (strip whitespace)
    data.columns = data.columns.str.strip()
    st.subheader("📋 Dataset Preview")
    st.dataframe(data.head())

    # --- NULL VALUES ---
    st.subheader("🧹 Missing Values")
    st.write(data.isnull().sum())

    # --- TRANSACTION TYPE COUNTS ---
    if "type" in data.columns:
        st.subheader("📊 Transaction Type Distribution")
        type_counts = data["type"].value_counts()
        pie_data = pd.DataFrame({
            "Transaction": type_counts.index,
            "Count": type_counts.values
        })

        fig = px.pie(
            pie_data,
            values="Count",
            names="Transaction",
            hole=0.5,
            title="Distribution of Transaction Types"
        )
        st.plotly_chart(fig, use_container_width=True)

        # --- CORRELATION ---
        st.subheader("📈 Correlation with isFraud")
        corr = data.corr(numeric_only=True)
        if "isFraud" in corr.columns:
            st.write(corr["isFraud"].sort_values(ascending=False))
        else:
            st.warning("Column 'isFraud' not found in dataset.")
        
        # --- CLEAN & MAP TRANSACTION TYPES ---
        # Make sure 'type' is a string, strip whitespace and uppercase
        data["type"] = data["type"].astype(str).str.strip().str.upper()

        type_map = {"CASH_OUT": 1, "PAYMENT": 2, "CASH_IN": 3, "TRANSFER": 4, "DEBIT": 5}
        data["type_mapped"] = data["type"].map(type_map)

        # Check required numeric columns exist
        required_numeric = ["amount", "oldbalanceOrg", "newbalanceOrig", "isFraud"]
        missing = [c for c in required_numeric if c not in data.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            # Fill or coerce numeric columns to avoid training errors
            data[required_numeric] = data[required_numeric].fillna(0)
            for c in required_numeric:
                data[c] = pd.to_numeric(data[c], errors="coerce").fillna(0)

            # --- SPLIT AND TRAIN MODEL ---
            y = data["isFraud"].astype(int).values
            x = data[["type_mapped", "amount", "oldbalanceOrg", "newbalanceOrig"]].fillna(0).values
            # remove rows where type_mapped is NaN
            valid_idx = ~pd.isna(x[:, 0])
            x = x[valid_idx]
            y = y[valid_idx]

            if len(y) < 10:
                st.error("Not enough valid rows to train a model.")
            else:
                xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.10, random_state=42)

                model = DecisionTreeClassifier(random_state=42)
                try:
                    model.fit(xtrain, ytrain)
                except Exception as e:
                    st.error(f"Model training failed: {e}")
                else:
                    ypred = model.predict(xtest)
                    accuracy = model.score(xtest, ytest)
                    st.success(f"✅ Model trained successfully with accuracy: {accuracy:.2f}")
                    st.subheader("🔎 Classification Report")
                    st.text(classification_report(ytest, ypred, zero_division=0))
                    # show confusion matrix
                    cm = confusion_matrix(ytest, ypred)
                    cm_df = pd.DataFrame(cm, index=["Actual_NoFraud", "Actual_Fraud"], columns=["Pred_NoFraud", "Pred_Fraud"]) if cm.shape == (2,2) else pd.DataFrame(cm)
                    st.write("Confusion Matrix:")
                    st.dataframe(cm_df)

            # --- USER INPUT FOR PREDICTION ---
            st.subheader("🔮 Predict Fraud for New Transaction")
            transaction_type = st.selectbox("Transaction Type", ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"])
            amount = st.number_input("Transaction Amount", min_value=0.0, value=1000.0, step=100.0)
            old_balance = st.number_input("Old Balance", min_value=0.0, value=1000.0, step=100.0)
            new_balance = st.number_input("New Balance", min_value=0.0, value=0.0, step=100.0)

            if st.button("🚀 Predict"):
                t = transaction_type.strip().upper()
                if t not in type_map:
                    st.error("Unknown transaction type selected")
                else:
                    features = np.array([[type_map[t], float(amount), float(old_balance), float(new_balance)]])
                    try:
                        prediction = model.predict(features)[0]
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")
                    else:
                        result = "Fraud" if int(prediction) == 1 else "No Fraud"
                        st.subheader(f"Prediction: **{result}**")
                        if int(prediction) == 1:
                            st.error("⚠️ This transaction is predicted to be fraudulent!")
                        else:
                            st.success("✅ This transaction appears legitimate.")
    else:
        st.warning("Dataset must include a 'type' column for analysis.")
else:
    st.info("👆 Please upload your `onlinefraud.csv` dataset to begin.")
