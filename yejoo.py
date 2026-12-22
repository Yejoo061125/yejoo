import pandas as pd

df = pd.read_csv("crime_ml_2021_2025.csv")

X = df.drop(columns=["범죄발생건수"])
y = df["범죄발생건수"]

X = pd.get_dummies(X)

print(X.head())
print(y.head())

