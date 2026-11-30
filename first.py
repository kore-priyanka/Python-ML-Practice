import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("student_info.csv")
print(df)
print(df.head())
print("\nDataset Information")
print(df.info())
print("\nMissing Values")
print(df.isnull().sum())
age_imputer = SimpleImputer(strategy='mean')
df[['Age']] = age_imputer.fit_transform(df[['Age']])
Dept_imputer = SimpleImputer(strategy='most_frequent')
df[['Dept']] = Dept_imputer.fit_transform(df[['Dept']])
CGPA_imputer = SimpleImputer(strategy='mean')
df[['CGPA']] = CGPA_imputer.fit_transform(df[['CGPA']])
City_imputer = SimpleImputer(strategy='most_frequent')
df[['City']] = City_imputer.fit_transform(df[['City']])
print("\nMissing Values After Preprocessing")
print(df.isnull().sum())

label_encoder = LabelEncoder()
df['Female'] = label_encoder.fit_transform(df['Female'])

print("\nDataset After Label Encoding")
print(df[['Female']].head())
df = pd.get_dummies(df,
                    columns=['Dept', 'City'],
                    drop_first=False)

print("\nDataset After One-Hot Encoding")
print(df.head())
print("\nFinal Dataset Shape")
print(df.shape)

print("\nFinal Dataset")
print(df.head())
df.to_csv("student_Data.csv", index=False)

print("\nPreprocessed dataset saved as student_Data.csv")