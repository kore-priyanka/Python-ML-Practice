
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Step 1: Load Titanic Dataset
data = pd.read_csv("titanic.csv")

# Step 2: Convert Sex into numeric values
data["Sex"] = data["Sex"].map({"male": 0, "female": 1})

# Step 3: Remove missing values
data = data.dropna(
    subset=["Age", "Sex", "Pclass", "Fare", "Survived"]
)

# Step 4: Select Features and Target
X = data[["Age", "Sex", "Pclass", "Fare"]]
y = data["Survived"]

# Step 5: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Step 6: Standardization
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 7: Create KNN Model
knn = KNeighborsClassifier(n_neighbors=5)

# Step 8: Train Model
knn.fit(X_train, y_train)

# Step 9: Prediction
y_pred = knn.predict(X_test)

# Step 10: Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Step 11: Precision
print("Precision:", precision_score(y_test, y_pred))

# Step 12: Recall
print("Recall:", recall_score(y_test, y_pred))

# Step 13: F1 Score
print("F1 Score:", f1_score(y_test, y_pred))

# Step 14: Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 15: Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 16: Visualization
plt.scatter(
    data["Age"],
    data["Fare"],
    c=data["Survived"]
)

plt.xlabel("Age")
plt.ylabel("Fare")
plt.title("Titanic Survival Prediction")

plt.show()
