import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df = pd.DataFrame([[1.0, 2.0]], columns=['A', 'B'])
scaler.fit(df)

X = pd.DataFrame([{'A': 3.0, 'B': 4.0}])
print("X before scaling:")
print(X)

X[['A', 'B']] = scaler.transform(X[['A', 'B']])
print("X after scaling:")
print(X)
