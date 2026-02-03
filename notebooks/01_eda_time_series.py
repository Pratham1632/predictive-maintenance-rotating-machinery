# ============================================================
# STEP 2: EDA & TIME-SERIES FRAMING
# File: 01_eda_time_series.py
# ============================================================

# -----------------------------
# 1. Imports
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)

# -----------------------------
# 2. Define column names
# -----------------------------
columns = (
    ["engine_id", "cycle"] +
    [f"op_setting_{i}" for i in range(1, 4)] +
    [f"sensor_{i}" for i in range(1, 22)]
)

# -----------------------------
# 3. Load data
# -----------------------------
train_path = "../data/train_FD001.txt"
test_path = "../data/test_FD001.txt"
rul_path = "../data/RUL_FD001.txt"

train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=columns)
test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=columns)
rul_df = pd.read_csv(rul_path, header=None, names=["RUL"])

# -----------------------------
# 4. Sort by time
# -----------------------------
train_df = train_df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
test_df = test_df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)

# -----------------------------
# 5. Create RUL (training data)
# -----------------------------
max_cycle = train_df.groupby("engine_id")["cycle"].max().reset_index()
max_cycle.columns = ["engine_id", "max_cycle"]

train_df = train_df.merge(max_cycle, on="engine_id", how="left")
train_df["RUL"] = train_df["max_cycle"] - train_df["cycle"]
train_df.drop(columns=["max_cycle"], inplace=True)

# -----------------------------
# 6. Sanity check
# -----------------------------
print("=== HEAD ===")
print(train_df[["engine_id", "cycle", "RUL"]].head())

print("\n=== TAIL ===")
print(train_df[["engine_id", "cycle", "RUL"]].tail())

# -----------------------------
# 7. Sensor variance analysis
# -----------------------------
sensor_cols = [col for col in train_df.columns if "sensor_" in col]
sensor_variance = train_df[sensor_cols].var().sort_values()

print("\n=== SENSOR VARIANCE ===")
print(sensor_variance)

# -----------------------------
# 8. Plot degradation for one engine
# -----------------------------
engine_1 = train_df[train_df["engine_id"] == 1]

plt.figure(figsize=(12, 6))
plt.plot(engine_1["cycle"], engine_1["sensor_2"], label="sensor_2")
plt.plot(engine_1["cycle"], engine_1["sensor_3"], label="sensor_3")
plt.plot(engine_1["cycle"], engine_1["sensor_4"], label="sensor_4")
plt.xlabel("Cycle")
plt.ylabel("Sensor Value")
plt.title("Sensor Degradation Over Time (Engine 1)")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# 9. Save processed data
# -----------------------------
train_df.to_csv("../data/train_with_rul.csv", index=False)

print("\nEDA & Time-series framing completed successfully.")
