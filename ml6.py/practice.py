
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load Dataset
data = load_iris()
X = data.data
y = data.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Create Models
models = [
    LogisticRegression(max_iter=1000),
    DecisionTreeClassifier(),
    KNeighborsClassifier(),
    SVC()
]

names = ['Logistic', 'Decision Tree', 'KNN', 'SVM']

results = []

# Train and Compare
for model in models:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    results.append([
        accuracy_score(y_test, pred),
        precision_score(y_test, pred, ),
        recall_score(y_test, pred, ),
        f1_score(y_test, pred, )
    ])

# Display Results
df = pd.DataFrame(results, index=names,
                  columns=['Accuracy', 'Precision', 'Recall', 'F1 Score'])

print(df)

# Bar Chart
df.plot(kind='bar')
plt.show()