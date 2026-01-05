import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv("students.csv")

# Features and target
X = df[["hours_studied"]].values
y = df["marks"].values

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Predicted marks:", predictions)
print("Actual marks:", y_test)

print("Slope (m):", model.coef_)
print("Intercept (b):", model.intercept_)
