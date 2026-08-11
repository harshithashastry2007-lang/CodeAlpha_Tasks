import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import joblib

# -----------------------------
# 1. Create sample credit dataset
# -----------------------------
np.random.seed(42)

n = 2000

data = pd.DataFrame({
    "income": np.random.randint(20000, 200000, n),
    "debt": np.random.randint(0, 100000, n),
    "credit_history_years": np.random.randint(1, 25, n),
    "late_payments": np.random.randint(0, 12, n),
    "credit_utilization": np.random.uniform(0.05, 1.0, n),
    "existing_loans": np.random.randint(0, 8, n)
})

# -----------------------------
# 2. Create credit risk target
# -----------------------------
risk_score = (
    (data["income"] > 60000).astype(int) * 2
    + (data["debt"] < 40000).astype(int) * 2
    + (data["credit_history_years"] > 5).astype(int)
    + (data["late_payments"] < 3).astype(int) * 2
    + (data["credit_utilization"] < 0.4).astype(int) * 2
    + (data["existing_loans"] < 3).astype(int)
)

data["creditworthy"] = (risk_score >= 6).astype(int)

# Save dataset
data.to_csv("credit_data.csv", index=False)

# -----------------------------
# 3. Split features and target
# -----------------------------
X = data.drop("creditworthy", axis=1)
y = data["creditworthy"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# 4. Train Random Forest model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# 5. Evaluate model
# -----------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nCREDIT SCORING MODEL PERFORMANCE")
print("--------------------------------")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

# -----------------------------
# 6. Save trained model
# -----------------------------
joblib.dump(model, "credit_model.pkl")

# Save metrics for Streamlit dashboard
metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "roc_auc": roc_auc
}

joblib.dump(metrics, "model_metrics.pkl")

print("\nModel saved successfully!")
print("Created files:")
print("- credit_model.pkl")
print("- model_metrics.pkl")
print("- credit_data.csv")