import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="ML Classification App", layout="wide")

st.title("Machine Learning Classification Models Deployment")
st.write("Upload a CSV test dataset, select a model, and view evaluation metrics.")

# Load scaler
scaler = joblib.load("model/scaler.pkl")

# Load models
models = {
    "Logistic Regression": joblib.load("model/logistic_model.pkl"),
    "Decision Tree": joblib.load("model/dt_model.pkl"),
    "KNN": joblib.load("model/knn_model.pkl"),
    "Naive Bayes": joblib.load("model/nb_model.pkl"),
    "Random Forest": joblib.load("model/rf_model.pkl"),
    "XGBoost": joblib.load("model/xgb_model.pkl"),
}

# Upload dataset
uploaded_file = st.file_uploader("Upload Test Dataset (CSV)", type=["csv"])

# Model selection
model_name = st.selectbox("Select Model", list(models.keys()))

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Preview of uploaded data:")
    st.dataframe(df.head())

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    model = models[model_name]

    # Scaling only for Logistic Regression & KNN
    if model_name in ["Logistic Regression", "KNN"]:
        X = scaler.transform(X)

    # Predictions
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    # Metrics
    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_prob)
    prec = precision_score(y, y_pred)
    rec = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    mcc = matthews_corrcoef(y, y_pred)

    st.subheader("Evaluation Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", round(acc, 4))
    col2.metric("AUC", round(auc, 4))
    col3.metric("Precision", round(prec, 4))

    col4, col5, col6 = st.columns(3)
    col4.metric("Recall", round(rec, 4))
    col5.metric("F1 Score", round(f1, 4))
    col6.metric("MCC", round(mcc, 4))

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    # Classification Report
    st.subheader("Classification Report")
    st.text(classification_report(y, y_pred))

else:
    st.info("Please upload the test CSV file to continue.")
