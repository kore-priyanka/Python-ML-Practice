import pandas as pd
import numpy as np


 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


df = pd.read_csv("titanic.csv")


print("First Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("Classes:", df[['Age', 'Sex','Pclass', 'Embarked','SibSp','Parch']].head())

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

df['Embarked'] = df['Embarked'].map({
    'S': 0,
    'C': 1,
    'Q': 2
})

df = df.dropna(subset=['Age', 'Sex', 'Pclass',  'Embarked',   'Parch', 'Survived'])


X = df[['Age', 'Sex', 'Pclass',  'Embarked', 'SibSp','Parch' ]]
y = df['Survived']



X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y


)
scaler = StandardScaler()


X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = LogisticRegression(max_iter=1000)


model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("\nAccuracy:", accuracy_score(y_test, y_pred))


print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))






