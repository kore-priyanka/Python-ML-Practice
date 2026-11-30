import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df.loc[0:, 'mean radius'] = np.nan
df.loc[5:9, 'mean texture'] = np.nan
print(df.head())

df['mean radius'] = SimpleImputer(strategy='mean').fit_transform(df[['mean radius']])
df['mean texture'] = SimpleImputer(strategy='median').fit_transform(df[['mean texture']])
print("Missing Values After Imputation:\n", df.isnull().sum().sum())
