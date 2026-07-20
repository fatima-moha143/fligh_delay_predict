# ==========================================
# utils.py
# Flight Delay Prediction
# Prepare raw input for prediction
# ==========================================

import json
import joblib
import pandas as pd

# ==========================================
# Load Saved Files
# ==========================================

with open("models/train_columns.json") as f:
    TRAIN_COLUMNS = json.load(f)

if isinstance(TRAIN_COLUMNS, dict):
    TRAIN_COLUMNS = list(TRAIN_COLUMNS.values())

SCALER = joblib.load(
    "models/flight_scaler.pkl"
)

SCALE_COLS = joblib.load(
    "models/scale_cols.joblib"
)


# ==========================================
# Prepare Features
# ==========================================

def prepare_features_from_raw(record: dict):

    # Create dataframe
    df = pd.DataFrame([record])

    # --------------------------------------
    # One-Hot Encoding
    # --------------------------------------

    df = pd.get_dummies(
        df,
        columns=[
            "Airline",
            "AirportFrom",
            "AirportTo"
        ]
    )

    # --------------------------------------
    # Add Missing Columns
    # --------------------------------------

    for col in TRAIN_COLUMNS:

        if col not in df.columns:

            df[col] = 0

    # --------------------------------------
    # Keep Training Column Order
    # --------------------------------------

    df = df.reindex(
        columns=TRAIN_COLUMNS,
        fill_value=0
    )

    # --------------------------------------
    # Scale Numerical Columns
    # --------------------------------------

    df[SCALE_COLS] = SCALER.transform(
        df[SCALE_COLS]
    )

    return df