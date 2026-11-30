
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 2. LOAD DATASET

df = pd.read_csv("user_behavior_dataset.csv")

print("Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())


# 3. DATA PREPROCESSING

# Remove unnecessary columns

df = df.drop(columns=[
    "User ID", "User Behavior Class", "Gender", "Age"
], errors="ignore")

df = df.drop_duplicates()

# Separate input and output

target = "Battery Drain (mAh/day)"

df[target] = pd.to_numeric(df[target], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=[target])
df = df[df[target] >= 0]

X = df.drop(target, axis=1)
y = df[target]

# Identify numerical and categorical columns

num = X.select_dtypes(include=np.number).columns
cat = X.select_dtypes(exclude=np.number).columns


# Numerical preprocessing

num_process = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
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


# 4. CORRELATION HEATMAP

corr = X.select_dtypes(include=np.number).copy()
corr[target] = y

plt.figure(figsize=(10, 6))

sns.heatmap(
    corr.corr(),
    annot=True,
    cmap="coolwarm",
    center=0
)

plt.title("Battery Drain Correlation Heatmap")
plt.show()


# 5. TRAIN TEST SPLITTING

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# 6. RANDOM FOREST MODEL

model = Pipeline([
    ("preprocess", preprocess),
    ("regressor", RandomForestRegressor(random_state=42))
])


# 7. HYPERPARAMETER TUNING

parameters = {
    "regressor__n_estimators": [100, 200],
    "regressor__max_depth": [5, 10, None],
    "regressor__min_samples_split": [2, 5],
    "regressor__min_samples_leaf": [1, 2]
}

grid = GridSearchCV(
    model,
    parameters,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

print("\nTraining Random Forest Model...")

grid.fit(X_train, y_train)

model = grid.best_estimator_

print("\nModel Trained Successfully!")


# 8. PREDICTION

y_pred = model.predict(X_test)

print("\nActual Values:", list(y_test[:5]))
print("Predicted Values:", y_pred[:5])


# 9. MODEL EVALUATION

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")

print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))


# 10. ACTUAL VS PREDICTED VALUES

result = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred
})

print("\nActual vs Predicted:")
print(result.head(10))

result.to_csv("battery_prediction_results.csv", index=False)


# 11. GRAPH AND DASHBOARD

sns.set_theme(style="darkgrid")

fig = plt.figure(figsize=(14, 10))

fig.suptitle(
    "PERSONAL BATTERY DRAIN PREDICTION DASHBOARD",
    fontsize=18,
    fontweight="bold",
    color="darkblue"
)

# Arrange graphs using GridSpec

gs = fig.add_gridspec(2, 4)

# Graph 1: Top Left

ax1 = fig.add_subplot(gs[0, 0:2])

ax1.scatter(y_test, y_pred, color="blue", alpha=0.7)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

ax1.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--"
)

ax1.set_xlabel("Actual Battery Drain")
ax1.set_ylabel("Predicted Battery Drain")
ax1.set_title("Actual vs Predicted")


# Graph 2: Top Right

residual = y_test.to_numpy() - y_pred

ax2 = fig.add_subplot(gs[0, 2:4])

ax2.scatter(y_pred, residual, color="orange", alpha=0.7)

ax2.axhline(y=0, color="red", linestyle="--")

ax2.set_xlabel("Predicted Values")
ax2.set_ylabel("Residuals")
ax2.set_title("Residual Graph")


# Graph 3: Bottom Center

ax3 = fig.add_subplot(gs[1, 1:3])

sns.histplot(
    residual,
    kde=True,
    color="green",
    ax=ax3
)

ax3.set_xlabel("Prediction Error")
ax3.set_ylabel("Frequency")
ax3.set_title("Error Distribution")


# Display Dashboard

plt.tight_layout()

plt.savefig("Battery_Dashboard.png", dpi=300)

plt.show()

print("\nDashboard Created Successfully!")


# 12. PROJECT DASHBOARD DETAILS

print("\n===== BATTERY DRAIN DASHBOARD =====")

print("Total Users:", len(df))

print("Average Battery Drain:", round(y.mean(), 2), "mAh/day")

print("MAE:", round(mae, 2))

print("RMSE:", round(rmse, 2))

print("R2 Score:", round(r2, 3))

print("Model: Random Forest Regression")


# 13. SAVE TRAINED MODEL

joblib.dump(model, "battery_prediction_model.pkl")

print("\nModel Saved Successfully!")


# 14. SAMPLE USER PREDICTION

loaded_model = joblib.load("battery_prediction_model.pkl")

# Enter sample user details

sample_user = pd.DataFrame([{
    "Device Model": "Xiaomi Mi 11",
    "Operating System": "Android",
    "App Usage Time (min/day)": 215,
    "Screen On Time (hours/day)": 5.2,
    "Number of Apps Installed": 45,
    "Data Usage (MB/day)": 1200
}])

# Predict battery drain

prediction = loaded_model.predict(sample_user)

print("\n===== SAMPLE USER PREDICTION =====")

print("\nUser Details:")
print(sample_user)

print("\nPredicted Battery Drain:",
      round(prediction[0], 2), "mAh/day")


print("\nPROJECT COMPLETED SUCCESSFULLY!")
