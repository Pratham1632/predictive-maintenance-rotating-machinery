# ============================================================
# STEP 3: FEATURE ENGINEERING (ROLLING WINDOWS)
# File: 02_feature_engineering.py
# ============================================================

import pandas as pd
import numpy as np

# -----------------------------
# 1. Load processed data
# -----------------------------
data_path = "../data/train_with_rul.csv"
df = pd.read_csv(data_path)

# Ensure correct ordering
df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)

# -----------------------------
# 2. Select sensor columns
# -----------------------------
sensor_cols = [col for col in df.columns if col.startswith("sensor_")]

# -----------------------------
# 3. Rolling window parameters
# -----------------------------
WINDOW_SIZE = 15

# -----------------------------
# 4. Rolling feature functions
# -----------------------------
def add_rolling_features(df, sensor, window):
    df[f"{sensor}_roll_mean"] = (
        df.groupby("engine_id")[sensor]
        .rolling(window)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df[f"{sensor}_roll_std"] = (
        df.groupby("engine_id")[sensor]
        .rolling(window)
        .std()
        .reset_index(level=0, drop=True)
    )

    df[f"{sensor}_roll_min"] = (
        df.groupby("engine_id")[sensor]
        .rolling(window)
        .min()
        .reset_index(level=0, drop=True)
    )

    df[f"{sensor}_roll_max"] = (
        df.groupby("engine_id")[sensor]
        .rolling(window)
        .max()
        .reset_index(level=0, drop=True)
    )

    return df

# -----------------------------
# 5. Apply rolling features
# -----------------------------
for sensor in sensor_cols:
    df = add_rolling_features(df, sensor, WINDOW_SIZE)

# -----------------------------
# 6. Drop rows with NaNs (from rolling)
# -----------------------------
df = df.dropna().reset_index(drop=True)

# -----------------------------
# 7. Save feature-engineered data
# -----------------------------
output_path = "../data/train_features.csv"
df.to_csv(output_path, index=False)

print("Feature engineering completed successfully.")
print(f"Final dataset shape: {df.shape}")

