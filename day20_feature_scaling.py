import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
 
data = {
    "hours_studied": [2, 4, 6, 8, 10],
    "sleep_hours": [6, 7, 6, 8, 7],
    "practice_tests": [1, 2, 3, 4, 5],
    "marks": [50, 60, 70, 85, 95]
}

df = pd.DataFrame(data)

X = df[["hours_studied", "sleep_hours", "practice_tests"]]
y = df["marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Before scaling:\n", X_train)
print("\nAfter scaling:\n", X_train_scaled)
