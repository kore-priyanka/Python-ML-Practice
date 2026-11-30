
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# Step 1: Load dataset
df = pd.read_csv("house_prices_practice.csv")

print("First Five Records")
print(df.head())

print("\nDataset Shape")
print(df.shape)

# Step 2: Select input and output
X = df[["LotArea"]]
y = df["SalePrice"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=25
)

# Step 4: Apply Standard Scaling
standard = StandardScaler()

X_train_std = standard.fit_transform(X_train)
X_test_std = standard.transform(X_test)

print("\nFirst Five Records of Scaled Training Data")

X_train_std_df = pd.DataFrame(
    X_train_std,
    columns=X_train.columns
)

print(X_train_std_df.head())

print("\nFirst Five Records of Scaled Testing Data")

X_test_std_df = pd.DataFrame(
    X_test_std,
    columns=X_test.columns
)

print(X_test_std_df.head())

# Step 5: Create and train model
model = LinearRegression()

model.fit(X_train_std, y_train)

# Step 6: Predict house prices
y_pred = model.predict(X_test_std)

# Step 7: Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

# Step 8: Display results
print("\nSimple Linear Regression Results")

print("Mean Absolute Error (MAE):", mae)

print("Mean Squared Error (MSE):", mse)

print("Root Mean Squared Error (RMSE):", rmse)

# Step 9: Actual vs Predicted Prices
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nActual vs Predicted Prices:")
print(results.head(10))
