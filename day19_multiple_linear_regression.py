import pandas as pd

data = {
    "hours_studied": [2, 4, 6, 8, 10],
    "sleep_hours": [6, 7, 6, 8, 7],
    "practice_tests": [1, 2, 3, 4, 5],
    "marks": [50, 60, 70, 85, 95]
}

df = pd.DataFrame(data)

X = df[["hours_studied", "sleep_hours", "practice_tests"]]
y = df["marks"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

y_pred = model.predict(X_test)

from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, y_pred)
print("MAE:", mae)
