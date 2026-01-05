import matplotlib
matplotlib.use("Agg")   # IMPORTANT: no GUI backend

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

# Simple dataset
data = {
    "hours_studied": [1, 2, 3, 4, 5, 6, 7],
    "marks": [40, 50, 65, 75, 80, 85, 87]
}

df = pd.DataFrame(data)

# Features and target
X = df[["hours_studied"]].values
y = df["marks"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Polynomial features (degree 2)
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train_poly, y_train)

# Predict
y_pred = model.predict(X_test_poly)

# ---- Visualization ----
plt.scatter(X, y, label="Actual Data")
plt.scatter(X_test, y_pred, color="red", label="Predicted Data")

# Smooth curve for polynomial regression
X_range = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
X_range_poly = poly.transform(X_range)
y_range_pred = model.predict(X_range_poly)
plt.plot(X_range, y_range_pred)

plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Polynomial Regression (Degree 2)")
plt.legend()

# Save plot instead of showing
plt.savefig("visuals/polynomial_regression_plot.png")
print("Plot saved as polynomial_regression_plot.png")

# print(X)
# print(y)