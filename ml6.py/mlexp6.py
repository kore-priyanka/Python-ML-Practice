import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix


data = fetch_california_housing()

X = data.data

y = data.target

# Convert house prices into 3 classes
# 0 = Low, 1 = Medium, 2 = High
y = np.digitize(y, [2, 4])


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Create Decision Tree
model = DecisionTreeClassifier(
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    criterion="gini",
    random_state=42
)


# Train model
model.fit(X_train, y_train)


# Predict
y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Recall
recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)


print("Accuracy:", accuracy)
print("Recall:", recall)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))