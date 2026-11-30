# 1. DATASET

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("user_behavior_dataset.csv")

print("Dataset Loaded Successfully!")
print(df.head())


# 2. DATA PREPROCESSING

# Remove unnecessary columns
df = df.drop(columns=["User ID"], errors="ignore")

# Separate input and output
X = df.drop("Battery Drain (mAh/day)", axis=1)
y = df["Battery Drain (mAh/day)"]

# Identify numerical and categorical columns
num = X.select_dtypes(include=np.number).columns
cat = X.select_dtypes(exclude=np.number).columns

# Numerical preprocessing
num_process = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
cat_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocess = ColumnTransformer([
    ("num", num_process, num),
    ("cat", cat_process, cat)
])

# Correlation
plt.figure(figsize=(8, 5))
sns.heatmap(df.select_dtypes(include=np.number).corr(),
            annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# 3. SPLITTING

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 4. MODEL TRAINING

model = Pipeline([
    ("preprocess", preprocess),
    ("regressor", Ridge(alpha=1.0))
])

model.fit(X_train, y_train)

print("Model Trained Successfully!")


# 5. PREDICTION

y_pred = model.predict(X_test)

print("\nActual Values:", list(y_test[:5]))
print("Predicted Values:", y_pred[:5])

print("\nMAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# 6. GRAPH AND DASHBOARD

plt.figure(figsize=(12, 5))

# Actual vs Predicted
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Battery Drain")
plt.ylabel("Predicted Battery Drain")
plt.title("Actual vs Predicted")

# Residual Graph
plt.subplot(1, 2, 2)
residual = y_test - y_pred
plt.scatter(y_pred, residual)
plt.axhline(y=0, color="red")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Graph")

plt.tight_layout()
plt.show()

# Dashboard
print("\n===== BATTERY DRAIN DASHBOARD =====")
print("Total Users:", len(df))
print("Average Battery Drain:", round(y.mean(), 2), "mAh/day")
print("Mean Absolute Error:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 2))
print("Model: Ridge Regression")