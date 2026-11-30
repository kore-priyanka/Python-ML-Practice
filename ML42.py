
import pandas as pd
import numpy as np


from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error



df = pd.read_csv("house_prices_practice.csv")



print("First Five Records:")
print(df.head())



print("\nDataset Shape:")
print(df.shape)


X = df[["LotArea"]]
y = df["SalePrice"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=25
)


model = LinearRegression()


model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)



print("\nSimple Linear Regression Results")
print(" ")


print("Slope (Coefficient):", model.coef_[0])
print("Intercept:", model.intercept_)

print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)


results = pd.DataFrame({

    "Actual Price": y_test.values,
    "Predicted Price": y_pred

})

print("\nActual vs Predicted Prices:")
print(results.head(10))