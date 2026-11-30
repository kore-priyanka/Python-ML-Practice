# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# 2. LOAD DATASET

df = pd.read_csv("user_behavior_dataset.csv")

print("\nDataset Loaded Successfully!")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())


# 3. DATA CLEANING

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.drop_duplicates(inplace=True)


# 4. SELECT TARGET VARIABLE

target = "Battery Drain (mAh/day)"

if target not in df.columns:
    raise ValueError("Target column not found!")

df[target] = pd.to_numeric(df[target], errors="coerce")
df.dropna(subset=[target], inplace=True)
df = df[df[target] >= 0]


# 5. SELECT INPUT AND OUTPUT

drop_columns = [target, "User ID", "User Behavior Class", "Gender", "Age"]

X = df.drop(columns=[col for col in drop_columns if col in df.columns])
y = df[target]

if X.shape[1] == 0:
    raise ValueError("No input features available!")


# 6. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# 7. CORRELATION HEATMAP

corr_data = X_train.select_dtypes(include=np.number).copy()
corr_data[target] = y_train

plt.figure(figsize=(12, 8))
sns.heatmap(corr_data.corr(), annot=True, cmap="Spectral", center=0)
plt.title("Battery Drain Correlation Heatmap", fontsize=15)
plt.tight_layout()
plt.show()


# 8. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS

num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
cat_cols = X_train.select_dtypes(exclude=np.number).columns.tolist()


# 9. DATA PREPROCESSING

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


# 10. BASELINE MODEL

baseline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DummyRegressor(strategy="mean"))
])

baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

baseline_mae = mean_absolute_error(y_test, baseline_pred)

print("\nBaseline MAE:", round(baseline_mae, 3))


# 11. RANDOM FOREST MODEL

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=42, n_jobs=1))
])


# 12. HYPERPARAMETER TUNING

parameters = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2]
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    pipeline,
    parameters,
    cv=cv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

print("\nTraining Random Forest Model...")

grid.fit(X_train, y_train)

model = grid.best_estimator_

print("\nBest Parameters:", grid.best_params_)


# 13. PREDICTION

y_pred = model.predict(X_test)


# 14. MODEL EVALUATION

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

mask = y_test.to_numpy() != 0

mape = np.mean(
    np.abs((y_test.to_numpy()[mask] - y_pred[mask]) /
           y_test.to_numpy()[mask])
) * 100 if mask.any() else np.nan

print("\n========== MODEL RESULTS ==========")
print("Baseline MAE:", round(baseline_mae, 3))
print("MAE:", round(mae, 3))
print("MSE:", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))
print("R2 Percentage:", round(r2 * 100, 2), "%")
print("MAPE:", round(mape, 2), "%")


# 15. SAVE ACTUAL AND PREDICTED VALUES

result = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred
})

print("\nActual vs Predicted:\n", result.head(10))

result.to_csv("battery_prediction_results.csv", index=False)


# 16. FEATURE IMPORTANCE

perm = permutation_importance(
    model, X_test, y_test,
    n_repeats=10,
    random_state=42,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

importance = pd.Series(
    perm.importances_mean,
    index=X_test.columns
).sort_values(ascending=False)

print("\nFeature Importance:\n", importance)


# 17. COLORFUL DASHBOARD

sns.set_theme(style="darkgrid")

fig, ax = plt.subplots(2, 2, figsize=(14, 9))

fig.suptitle(
    "PERSONAL BATTERY DRAIN PREDICTION DASHBOARD",
    fontsize=18,
    color="darkblue",
    fontweight="bold"
)

# Graph 1: Actual vs Predicted

ax[0, 0].scatter(y_test, y_pred, color="royalblue", alpha=0.7)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

ax[0, 0].plot([minimum, maximum], [minimum, maximum], "r--")

ax[0, 0].set_title("Actual vs Predicted")
ax[0, 0].set_xlabel("Actual Battery Drain")
ax[0, 0].set_ylabel("Predicted Battery Drain")


# Graph 2: Residual Plot

residuals = y_test.to_numpy() - y_pred

ax[0, 1].scatter(y_pred, residuals, color="orange", alpha=0.7)
ax[0, 1].axhline(0, color="red", linestyle="--")
ax[0, 1].set_title("Residual Error")


# Graph 3: Error Distribution

sns.histplot(residuals, kde=True, color="green", ax=ax[1, 0])
ax[1, 0].set_title("Error Distribution")


# Graph 4: Feature Importance

importance.head(10).sort_values().plot(
    kind="barh",
    color="purple",
    ax=ax[1, 1]
)

ax[1, 1].set_title("Top 10 Important Features")
ax[1, 1].set_xlabel("Importance")


# Display Dashboard

plt.tight_layout()
plt.savefig("Battery_Dashboard.png", dpi=300)
plt.show()

print("\nColorful Dashboard Created Successfully!")


# 18. SAVE TRAINED MODEL

joblib.dump(model, "battery_prediction_model.pkl")

print("\nModel Saved Successfully!")


# 19. LOAD MODEL AND TEST

loaded_model = joblib.load("battery_prediction_model.pkl")

sample_data = X_test.iloc[:5]
predictions = loaded_model.predict(sample_data)

print("\nSample Battery Drain Predictions:")

for i, prediction in enumerate(predictions):
    print(f"User {i+1}: {prediction:.2f} mAh/day")


print("\nPROJECT COMPLETED SUCCESSFULLY!")