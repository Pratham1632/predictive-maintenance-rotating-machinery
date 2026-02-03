# ============================================================
# STEP 5: RUL REGRESSION
# File: 04_rul_regression.py
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load feature-engineered data
# -----------------------------
data_path = "../data/train_features.csv"
df = pd.read_csv(data_path)

# -----------------------------
# 2. Prepare features & target
# -----------------------------
X = df.drop(columns=["engine_id", "cycle", "RUL"])
y = df["RUL"]

# -----------------------------
# 3. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# 4. Train regression model
# -----------------------------
rul_model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

rul_model.fit(X_train, y_train)

# -----------------------------
# 5. Predictions
# -----------------------------
y_pred = rul_model.predict(X_test)

# -----------------------------
# 6. Evaluation
# -----------------------------
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)

print(f"RMSE: {rmse:.2f}")
print(f"MAE : {mae:.2f}")

# -----------------------------
# 7. True vs Predicted plot
# -----------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    label="Perfect Prediction"
)
plt.xlabel("True RUL")
plt.ylabel("Predicted RUL")
plt.title("True vs Predicted Remaining Useful Life")
plt.legend()
plt.tight_layout()
plt.show()
