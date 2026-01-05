import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

data = {
    "hours_studied": [2, 4, 6, 8, 10],
    "sleep_hours": [6, 7, 6, 8, 7],
    "practice_tests": [1, 2, 3, 4, 5],
    "marks": [50, 60, 70, 85, 95]
}

df = pd.DataFrame(data)

X = df[["hours_studied", "sleep_hours", "practice_tests"]]
y = df["marks"]

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=5,
    scoring="neg_mean_absolute_error"
)

# if we do it without pipeline it will look like this --------

# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# model = LinearRegression()
# scores = cross_val_score(model, X_scaled, y, cv=5)


mae_scores = -scores

print("MAE for each fold:", mae_scores)
print("Average MAE:", mae_scores.mean())
