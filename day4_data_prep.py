import pandas as pd
import numpy as np

# load data
df = pd.read_csv("students.csv")

print("Full Data:")
print(df)

# feature (input)
X = df[["hours_studied"]]

# target (output)
y = df["marks"]

print("\nFeatures (X):")
print(X)

print("\nTarget (y):")
print(y)

# convert to numpy
X_np = X.values
y_np = y.values

print("\nX as NumPy array:", X_np)
print("y as NumPy array:", y_np)
