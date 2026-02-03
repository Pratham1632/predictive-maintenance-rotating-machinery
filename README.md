# Predictive Maintenance on Rotating Machinery  
### Industrial Data Science | Time-Series ML | RUL Prognostics

---

## 📌 Project Overview
This project implements an **end-to-end predictive maintenance system** for rotating machinery using **multivariate sensor time-series data**.  
The objective is to **anticipate equipment failures** and **estimate Remaining Useful Life (RUL)** to enable proactive, condition-based maintenance.

The solution closely mirrors **real-world industrial prognostics workflows** used in manufacturing, automotive, and energy systems.

---

## 🏭 Business Problem
Unplanned equipment failures lead to:
- Production downtime
- Increased maintenance costs
- Safety risks

This project addresses two critical industrial questions:

1. **Failure Classification**  
   → *Will the machine fail within the next N operating cycles?*

2. **Remaining Useful Life (RUL) Prediction**  
   → *How many cycles remain before the machine fails?*

---

## 📊 Dataset
- **NASA CMAPSS Turbofan Engine Degradation Dataset**
- Dataset variant: **FD001**
- Multivariate sensor readings recorded across full engine lifecycles until failure

Each engine represents an independent time-series with gradual degradation behavior, making it ideal for predictive maintenance modeling.

---

## 🧠 Methodology

### 1️⃣ Exploratory Data Analysis & Time-Series Framing
- Analyzed degradation trends across sensor signals
- Sorted data by engine and cycle to preserve temporal order
- Computed Remaining Useful Life (RUL) as a supervised learning target
- Identified informative and non-informative sensors

### 2️⃣ Feature Engineering
- Applied rolling-window statistics per engine:
  - Rolling mean
  - Rolling standard deviation
  - Rolling minimum & maximum
- Captured temporal degradation patterns while preventing data leakage
- Generated a model-ready feature matrix

### 3️⃣ Failure Classification (Early Warning System)
- Framed a binary classification problem:
  - **Failure = 1 if RUL ≤ 30 cycles**
- Addressed severe class imbalance using ensemble learning
- Evaluated performance using **Precision–Recall AUC**, which is critical for rare-event prediction

### 4️⃣ Remaining Useful Life (RUL) Regression
- Trained regression models to estimate continuous RUL values
- Evaluated using:
  - Root Mean Squared Error (RMSE)
  - Mean Absolute Error (MAE)
- Visualized true vs predicted RUL to analyze prognostics accuracy and uncertainty

---

## 📈 Results

### 🔹 Failure Classification
- **Precision–Recall AUC ≈ 0.98**
- High precision maintained across most recall levels
- Enables reliable early failure detection with minimal false alarms

### 🔹 RUL Prediction
- Accurate predictions near failure stages (low RUL)
- Higher uncertainty during early life, which is expected due to weak degradation signals
- Behavior consistent with real industrial prognostics systems

---

## 🛠️ Tech Stack
- **Programming Language:** Python  
- **Data Processing:** Pandas, NumPy  
- **Machine Learning:** Scikit-learn  
- **Visualization:** Matplotlib, Seaborn  

---
### 📁 Project Structure
```text
predictive-maintenance-rotating-machinery/
|
|--- data/
|    |--- train_FD001.txt # Raw CMAPSS training data
|    |--- test_FD001.txt # Raw CMAPSS test data
|    |--- RUL_FD001.txt # Ground-truth RUL for test set
|    |--- train_with_rul.csv # Training data with computed RUL
|    L--- train_features.csv # Feature-engineered dataset
|
|--- notebooks/
|    |--- 01_eda_time_series.py # EDA & time-series framing
|    |--- 02_feature_engineering.py # Rolling-window feature creation
|    |--- 03_failure_classification.py # Early failure prediction model
|    L--- 04_rul_regression.py # RUL regression model
|
|--- src/ # Reusable pipeline logic (future scope)
|--- app/ # Deployment layer (future scope)
|
|--- README.md # Project documentation
|--- requirements.txt # Python dependencies
L--- .gitignore # Files ignored by Git
```




---

## 🚀 Future Enhancements
- Add real-time inference API using Flask
- Extend modeling to multiple operating conditions (FD002–FD004)
- Apply deep learning models (LSTM) for sequence-based RUL prediction
- Deploy the solution on cloud infrastructure (AWS / Azure)

---

## 👤 Author
**Pratham Yadav Borkar**  
Aspiring Data Scientist | Industrial ML & Time-Series Analytics  

---

## 📎 Key Takeaway
This project demonstrates a **production-aligned industrial data science workflow**, covering:
- Time-series framing
- Feature engineering
- Early failure detection
- Prognostics-based RUL estimation

Designed to reflect **real-world predictive maintenance systems**, not academic or toy ML examples.
