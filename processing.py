import json
import os

import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
# --------------------------------
# 1) Load Dataset
# --------------------------------
CSV_PATH = "dataset/airlines_delay.csv"
OUT_PATH = "dataset/clean_airlines_delay.csv"
df = pd.read_csv(CSV_PATH)

print("\n=== INITIAL HEAD ===")
print(df.head())

print("\n=== INITIAL INFO ===")
print(df.info())

print("\n=== INITIAL MISSING VALUES ===")
print(df.isnull().sum())
print("\n=== INITIAL DUPLICATES ===")
print(df.duplicated().sum())
# --------------------------------
# Remove Duplicates
# --------------------------------

before = df.shape[0]

df = df.drop_duplicates()

after = df.shape[0]

print(f"Removed duplicates: {before} -> {after}")
# --------------------------------
# 2) remove Invalid Flights
# --------------------------------

print("\nRemoving invalid flights (Length = 0)...")

before = df.shape[0]

df = df[df["Length"] > 0]

after = df.shape[0]

print(f"Rows: {before} -> {after}")
# --------------------------------
# 3) Reset Index
# --------------------------------
df.reset_index(drop=True, inplace=True)
# --------------------------------
# 4) Prepare Features
# --------------------------------
X = df.drop(columns=["Class"])
# --------------------------------
# 5) One-Hot Encoding
# --------------------------------
X = pd.get_dummies(
    X,
    columns=[
        "Airline",
        "AirportFrom",
        "AirportTo"
    ],
    drop_first=True
)

# --------------------------------
# 6) Scale Numerical Features
# --------------------------------
scale_cols = [
    "Flight",
    "Time",
    "Length",
    "DayOfWeek"
]

scaler = StandardScaler()

X[scale_cols] = scaler.fit_transform(X[scale_cols])
# --------------------------------
# 7) Save Training Columns
# --------------------------------
os.makedirs("models", exist_ok=True)

TRAIN_COLUMNS = X.columns.tolist()

json.dump(
    TRAIN_COLUMNS,
    open("models/train_columns.json", "w")
)
joblib.dump(
    scaler,
    "models/flight_scaler.pkl"
)

joblib.dump(
    scale_cols,
    "models/scale_cols.joblib"
)

print(f"\nSaved scaler + {len(TRAIN_COLUMNS)} train columns -> models/")
df.to_csv(
    OUT_PATH,
    index=False
)

print("\n=== FINAL HEAD ===")
print(df.head())

print("\n=== FINAL INFO ===")
print(df.info())

print("\n=== FINAL MISSING VALUES ===")
print(df.isnull().sum())

print(f"\nSaved cleaned dataset to {OUT_PATH}")