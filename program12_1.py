
# Experiment No. 12
# Evaluate Machine Learning Regression Models
# Dataset: Housing Price Prediction

# Step 1: Import required libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 2: Load the Housing dataset
df = pd.read_csv("house_prices_practice.csv")

print("Dataset Loaded Successfully")
print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

# Step 3: Separate input features and target values
X = df.drop(["Id", "SalePrice"], axis=1)
y = df["SalePrice"]

print("\nInput Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())

# Step 4: Handle missing values
X = X.fillna(X.mean())
y = y.fillna(y.mean())

# Step 5: Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Step 6: Initialize regression models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

# Step 7: Train and evaluate the models
results = []

for name, model in models.items():

    # Train the model
    model.fit(X_train, y_train)

    # Predict house prices
    y_pred = model.predict(X_test)

    # Calculate performance metrics
    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    # Display individual model results
    print("\n================================")
    print("Model:", name)
    print("================================")

    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    # Display actual and predicted prices
    comparison = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": y_pred
    })

    print("\nActual vs Predicted Prices:")
    print(comparison.head())

# Step 8: Display comparative analysis
results_df = pd.DataFrame(results)

print("\n================================")
print("COMPARATIVE ANALYSIS")
print("================================")

print(results_df.round(2).to_string(index=False))

# Step 9: Identify the best performing model
best_model = results_df.loc[
    results_df["RMSE"].idxmin()
]

print("\nBest Performing Model:")
print(best_model["Model"])

print("Lowest RMSE:", best_model["RMSE"])
print("R2 Score:", best_model["R2 Score"])


