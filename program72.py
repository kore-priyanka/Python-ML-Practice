
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Step 1: Load Titanic dataset
df = pd.read_csv("Titanic.csv")

print("First Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# Step 2: Select required columns
df = df[["Pclass", "Sex", "Age", "SibSp",
         "Parch", "Fare", "Survived"]]

# Step 3: Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())

df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Step 4: Convert categorical data into numbers
df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})

# Step 5: Select input and output
X = df.drop("Survived", axis=1)

y = df["Survived"]

# Step 6: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 7: Apply Standard Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# Step 8: Create Naive Bayes model
model = GaussianNB()

# Step 9: Train the model
model.fit(X_train, y_train)

# Step 10: Predict survival
y_pred = model.predict(X_test)

# Step 11: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

# Step 12: Display results
print("\nNaive Bayes Classification Results")

print("Accuracy:", accuracy)

print("Precision:", precision)

print("Recall:", recall)

print("F1-Score:", f1)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 13: Actual vs Predicted
results = pd.DataFrame({
    "Actual Survival": y_test.values,
    "Predicted Survival": y_pred
})

print("\nActual vs Predicted Survival:")
print(results.head(10))
