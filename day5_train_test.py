import pandas as pd
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv("students.csv")

# Features and target
X = df[["hours_studied"]].values  # 2D
y = df["marks"].values            # 1D

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train:\n", X_train)
print("X_test:\n", X_test)
print("y_train:\n", y_train)
print("y_test:\n", y_test)
