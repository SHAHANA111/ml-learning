import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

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

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
print("MAE:", mae)
