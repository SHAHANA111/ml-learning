# install pandas
import pandas as pd

# load data
data = pd.read_csv("students.csv")

# show first 5 rows
# print(data.head(2))

# show column names
# print(data.columns)

# basic info
print(data.info())
