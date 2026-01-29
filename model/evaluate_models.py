import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("breast_cancer_full.csv")
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Train-test split (same as training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Load scaler
scaler = joblib.load("model/scaler.pkl")
X_test_scaled = scaler.transform(X_test)

# Load models
models = {
    "Logistic Regression": joblib.load("model/logistic_model.pkl"),
    "Decision Tree": joblib.load("model/dt_model.pkl"),
    "KNN": joblib.load("model/knn_model.pkl"),
    "Naive Bayes": joblib.load("model/nb_model.pkl"),
    "Random Forest": joblib.load("model/rf_model.pkl"),
    "XGBoost": joblib.load("model/xgb_model.pkl"),
}

results = []

for name, model in models.items():
    # Select scaled or unscaled data
    if name in ["Logistic Regression", "KNN"]:
        X_eval = X_test_scaled
    else:
        X_eval = X_test

    y_pred = model.predict(X_eval)
    y_prob = model.predict_proba(X_eval)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    results.append([name, acc, auc, prec, rec, f1, mcc])

# Create results table
results_df = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"
])

print("\nEvaluation Results:\n")
print(results_df)

# Save results for README & PDF
results_df.to_csv("model/model_evaluation_results.csv", index=False)
print("\nResults saved to model/model_evaluation_results.csv")
