import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave using a Random Forest model.")


@st.cache_data
def load_data():
    return pd.read_csv("customer_churn.csv")


@st.cache_resource
def train_model(data):
    df = data.copy()

    required_columns = [
        "age", "tenure_months", "contract", "internet_type",
        "monthly_charges", "support_calls", "churn"
    ]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(missing_columns))

    df = df.drop_duplicates()

    df["monthly_charges"] = (
        df["monthly_charges"].astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")

    for col in ["age", "tenure_months", "monthly_charges", "support_calls"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["age"] > 100, "age"] = None
    df["churn"] = df["churn"].astype(str).str.strip().str.capitalize()
    df = df[df["churn"].isin(["Yes", "No"])].copy()

    if df.empty:
        raise ValueError("No valid Yes/No values were found in the churn column.")

    numeric_cols = ["age", "tenure_months", "monthly_charges", "support_calls"]
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    df["contract"] = df["contract"].astype(str).str.strip().str.lower()
    df["contract"] = df["contract"].replace({
        "month to month": "month-to-month",
        "month-to-month": "month-to-month",
        "one year": "one year",
        "two year": "two year",
    })
    df["internet_type"] = df["internet_type"].astype(str).str.strip().str.capitalize()
    df["internet_type"] = df["internet_type"].replace({"Fibre": "Fiber", "Dsl": "DSL"})

    for col in ["contract", "internet_type"]:
        mode_values = df[col].mode()
        fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"
        df[col] = df[col].replace(["nan", "None", ""], pd.NA).fillna(fill_value)

    contract_map = {"month-to-month": 0, "one year": 1, "two year": 2}
    df["contract"] = df["contract"].map(contract_map)
    if df["contract"].isna().any():
        df["contract"] = df["contract"].fillna(df["contract"].median())

    df = pd.get_dummies(df, columns=["internet_type"], dtype=int)
    X = df.drop(columns="churn")
    y = df["churn"]
    feature_columns = X.columns.tolist()

    if y.nunique() < 2:
        raise ValueError("The churn column must contain both Yes and No classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        oob_score=True,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return {
        "model": model,
        "features": feature_columns,
        "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "oob_score": model.oob_score_,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=model.classes_),
        "report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }


try:
    raw_df = load_data()
    results = train_model(raw_df)
    model = results["model"]

    st.sidebar.success("Dataset loaded successfully.")
    st.sidebar.write(f"Rows: {len(raw_df)}")
    st.sidebar.write(f"Columns: {len(raw_df.columns)}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📁 Dataset", "📈 Model Performance", "⭐ Feature Importance", "🔮 Predict Churn"
    ])

    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(raw_df.head(10), use_container_width=True)
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", len(raw_df))
        col2.metric("Total Columns", len(raw_df.columns))
        col3.metric("Duplicate Rows", int(raw_df.duplicated().sum()))

        st.subheader("Churn Distribution")
        churn_counts = raw_df["churn"].astype(str).str.strip().str.capitalize().value_counts()
        st.bar_chart(churn_counts)

    with tab2:
        st.subheader("Random Forest Model Performance")
        c1, c2, c3 = st.columns(3)
        c1.metric("Training Accuracy", f"{results['train_accuracy']:.2%}")
        c2.metric("Testing Accuracy", f"{results['test_accuracy']:.2%}")
        c3.metric("OOB Score", f"{results['oob_score']:.2%}")

        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots()
        display = ConfusionMatrixDisplay(
            confusion_matrix=results["confusion_matrix"],
            display_labels=model.classes_
        )
        display.plot(ax=ax, cmap="Blues", colorbar=False)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Classification Report")
        report_df = pd.DataFrame(results["report"]).transpose()
        st.dataframe(report_df.round(3), use_container_width=True)

    with tab3:
        st.subheader("Feature Importance")
        importance = pd.Series(
            model.feature_importances_, index=results["features"]
        ).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(9, 5))
        importance.plot(kind="barh", ax=ax)
        ax.set_xlabel("Importance")
        ax.set_ylabel("Features")
        ax.set_title("Random Forest Feature Importance")
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(
            importance.sort_values(ascending=False).round(3).rename("Importance"),
            use_container_width=True
        )

    with tab4:
        st.subheader("New Customer Details")
        st.write("Enter customer details below to predict churn.")

        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=28)
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=3)
            contract_label = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
        with col2:
            monthly_charges = st.number_input(
                "Monthly Charges", min_value=0.0, value=1200.0, step=50.0
            )
            support_calls = st.number_input(
                "Support Calls", min_value=0, max_value=100, value=4
            )
            internet_type = st.selectbox("Internet Type", ["Cable", "DSL", "Fiber"])

        contract_value = {
            "Month-to-month": 0, "One year": 1, "Two year": 2
        }[contract_label]

        input_data = pd.DataFrame([{
            "age": age,
            "tenure_months": tenure,
            "contract": contract_value,
            "monthly_charges": monthly_charges,
            "support_calls": support_calls,
            "internet_type_Cable": int(internet_type == "Cable"),
            "internet_type_DSL": int(internet_type == "DSL"),
            "internet_type_Fiber": int(internet_type == "Fiber"),
        }])
        input_data = input_data.reindex(columns=results["features"], fill_value=0)

        if st.button("Predict Churn", type="primary"):
            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]
            probability_by_class = dict(zip(model.classes_, probabilities))

            if prediction == "Yes":
                st.error("⚠️ Prediction: The customer is likely to leave (Churn = Yes).")
            else:
                st.success("✅ Prediction: The customer is likely to stay (Churn = No).")

            p1, p2 = st.columns(2)
            p1.metric("Churn Probability", f"{probability_by_class.get('Yes', 0):.1%}")
            p2.metric("Retention Probability", f"{probability_by_class.get('No', 0):.1%}")
            st.progress(float(probability_by_class.get("Yes", 0)))

except FileNotFoundError:
    st.error("The file 'customer_churn.csv' was not found. Place it in the same folder as app.py.")
except Exception as error:
    st.error(f"An error occurred: {error}")
    st.info("Please check the CSV column names and data format.")
