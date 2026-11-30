# 1. DATASET

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("user_behavior_dataset.csv")

print("Dataset Loaded Successfully!")
print(df.head())
print("Dataset Shape:", df.shape)


# 2. DATA PREPROCESSING

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.drop_duplicates(inplace=True)

target = "Battery Drain (mAh/day)"

df[target] = pd.to_numeric(df[target], errors="coerce")
df.dropna(subset=[target], inplace=True)
df = df[df[target] >= 0]

drop_columns = [target, "User ID", "User Behavior Class",
                "Gender", "Age"]

X = df.drop(columns=[col for col in drop_columns if col in df.columns])
y = df[target]

num_cols = X.select_dtypes(include=np.number).columns
cat_cols = X.select_dtypes(exclude=np.number).columns

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])


# 3. TRAIN-TEST SPLITTING

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Correlation Heatmap

corr_data = X_train.select_dtypes(include=np.number).copy()
corr_data[target] = y_train

plt.figure(figsize=(10, 6))
sns.heatmap(corr_data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# 4. MODEL TRAINING + HYPERPARAMETER TUNING

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=42))
])

# Parameters for tuning

parameters = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10]
}

grid = GridSearchCV(
    pipeline,
    parameters,
    cv=3,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

print("\nTraining Model...")

grid.fit(X_train, y_train)

model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)
print("Model Trained Successfully!")


# 5. PREDICTION

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")

print("MAE:", round(mae, 3))
print("MSE:", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))
print("R2 Percentage:", round(r2 * 100, 2), "%")

result = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred
})

print("\nActual vs Predicted:")
print(result.head(10))


# 6. GRAPH AND DASHBOARD

sns.set_theme(style="darkgrid")

fig, ax = plt.subplots(2, 2, figsize=(14, 9))

fig.suptitle(
    "PERSONAL BATTERY DRAIN PREDICTION DASHBOARD",
    fontsize=16,
    fontweight="bold"
)

# Graph 1: Actual vs Predicted

ax[0, 0].scatter(y_test, y_pred, color="blue", alpha=0.7)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

ax[0, 0].plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--"
)

ax[0, 0].set_title("Actual vs Predicted")
ax[0, 0].set_xlabel("Actual")
ax[0, 0].set_ylabel("Predicted")


# Graph 2: Residual Plot

residuals = y_test.to_numpy() - y_pred

ax[0, 1].scatter(y_pred, residuals, color="orange")
ax[0, 1].axhline(0, color="red", linestyle="--")
ax[0, 1].set_title("Residual Plot")


# Graph 3: Error Distribution

sns.histplot(residuals, kde=True, color="green", ax=ax[1, 0])
ax[1, 0].set_title("Error Distribution")


# Graph 4: Battery Drain Comparison

ax[1, 1].plot(y_test.to_numpy()[:30], label="Actual", marker="o")
ax[1, 1].plot(y_pred[:30], label="Predicted", marker="x")

ax[1, 1].set_title("Battery Drain Comparison")
ax[1, 1].set_xlabel("Users")
ax[1, 1].set_ylabel("Battery Drain")
ax[1, 1].legend()


# Display Dashboard

plt.tight_layout()
plt.savefig("Battery_Dashboard.png", dpi=300)
plt.show()

print("\nDashboard Created Successfully!")
print("\nPROJECT COMPLETED SUCCESSFULLY!")