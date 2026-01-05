import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score


data = {
    "hours_studied": [1, 2, 3, 4, 5, 6, 7],
    "marks": [40, 50, 65, 75, 80, 85, 87]
}

df = pd.DataFrame(data)

X = df[["hours_studied"]]
y = df["marks"]

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

poly_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2)),
    ("model", LinearRegression())
])

linear_scores = cross_val_score(
    linear_pipeline, X, y,
    cv=5, scoring="neg_mean_absolute_error"
)

poly_scores = cross_val_score(
    poly_pipeline, X, y,
    cv=5, scoring="neg_mean_absolute_error"
)

print("Linear MAE:", -linear_scores.mean())
print("Polynomial MAE:", -poly_scores.mean())

# simple model is prefered if performance is similar