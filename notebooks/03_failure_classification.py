# ============================================================
# STEP 4: FAILURE CLASSIFICATION
# File: 03_failure_classification.py
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    precision_recall_curve,
    auc
)
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load feature-engineered data
# -----------------------------
data_path = "../data/train_features.csv"
df = pd.read_csv(data_path)

# -----------------------------
# 2. Create failure label
# -----------------------------
FAILURE_THRESHOLD = 30  # cycles

df["failure"] = (df["RUL"] <= FAILURE_THRESHOLD).astype(int)

print(df["failure"].value_counts())

# -----------------------------
# 3. Prepare features & target
# -----------------------------
X = df.drop(columns=["engine_id", "cycle", "RUL", "failure"])
y = df["failure"]

# -----------------------------
# 4. Train-test split (stratified)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# 5. Train Random Forest
# -----------------------------
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# -----------------------------
# 6. Evaluate model
# -----------------------------
y_pred_proba = rf.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC-AUC: {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, rf.predict(X_test)))

# -----------------------------
# 7. Precision-Recall Curve
# -----------------------------
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve (Failure Classification)")
plt.legend()
plt.tight_layout()
plt.show()
