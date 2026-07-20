# ===============================
# Flight Delay Prediction Classification
# - Logistic Regression
# - Random Forest
# - Gradient Boosting
# - Uses cleaned flight dataset
# - Clear comments at every step
# - Plus joblib save for the API
# ===============================

import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

RANDOM_STATE = 42

# --------------------------------
# 1) Load the cleaned dataset
# --------------------------------
CSV_PATH = "dataset/clean_airlines_delay.csv"

df = pd.read_csv(CSV_PATH)

print("\n=== DATASET SHAPE ===")
print(df.shape)

print("\n=== FIRST 5 ROWS ===")
print(df.head())

# --------------------------------
# 2) Split features (X) and target (y)
# --------------------------------
X = df.drop(columns=["Class"])
y = df["Class"]







# --------------------------------
# 3) Train/Test Split
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n=== SPLIT SIZES ===")
print(f"Train: {X_train.shape[0]}")
print(f"Test : {X_test.shape[0]}")


# --------------------------------
# 4) Train Classifiers
# --------------------------------

log_reg = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE
)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE
)

gb = GradientBoostingClassifier(
    random_state=RANDOM_STATE
)

print("\nTraining Logistic Regression...")
log_reg.fit(X_train, y_train)

print("Training Random Forest...")
rf.fit(X_train, y_train)

print("Training Gradient Boosting...")
gb.fit(X_train, y_train)


# --------------------------------
# 5) Helper Functions
# --------------------------------

def print_metrics(name, y_true, y_pred):

    acc = accuracy_score(y_true, y_pred)
    pre = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"\n{name}")
    print("-" * 40)
    print(classification_report(y_true, y_pred))

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {pre:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nConfusion Matrix")
    print(confusion_matrix(y_true, y_pred))

    return acc, pre, rec, f1


def delay_label(v):
    return "Delayed (1)" if v == 1 else "On-Time (0)"


# --------------------------------
# 6) Evaluate Models
# --------------------------------

lr_pred = log_reg.predict(X_test)
rf_pred = rf.predict(X_test)
gb_pred = gb.predict(X_test)

lr_scores = print_metrics(
    "Logistic Regression",
    y_test,
    lr_pred
)

rf_scores = print_metrics(
    "Random Forest",
    y_test,
    rf_pred
)

gb_scores = print_metrics(
    "Gradient Boosting",
    y_test,
    gb_pred
)


# --------------------------------
# 7) Compare Models
# --------------------------------

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "Accuracy": [
        lr_scores[0],
        rf_scores[0],
        gb_scores[0]
    ],
    "Precision": [
        lr_scores[1],
        rf_scores[1],
        gb_scores[1]
    ],
    "Recall": [
        lr_scores[2],
        rf_scores[2],
        gb_scores[2]
    ],
    "F1 Score": [
        lr_scores[3],
        rf_scores[3],
        gb_scores[3]
    ]
})

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")
print(results)

best_index = results["F1 Score"].idxmax()
best_model_name = results.loc[best_index, "Model"]

print(f"\nBest Model : {best_model_name}")
# --------------------------------
# 8) Save Training Columns
# --------------------------------
TRAIN_COLUMNS = X.columns.tolist()

joblib.dump(
    TRAIN_COLUMNS,
    "models/train_columns.joblib"
)


# --------------------------------
# 9) Save Models
# --------------------------------

joblib.dump(
    log_reg,
    "models/logistic_model.joblib"
)

joblib.dump(
    rf,
    "models/random_forest_model.joblib"
)

joblib.dump(
    gb,
    "models/gradient_boosting_model.joblib"
)

if best_model_name == "Logistic Regression":
    joblib.dump(log_reg, "models/best_model.joblib")

elif best_model_name == "Random Forest":
    joblib.dump(rf, "models/best_model.joblib")

else:
    joblib.dump(gb, "models/best_model.joblib")

print("\nModels saved successfully.")


# --------------------------------
# 10) Single Flight Prediction
# --------------------------------

i = 0

x_one = X_test.iloc[[i]]
y_true = y_test.iloc[i]

print("\n==============================")
print("SINGLE FLIGHT CHECK")
print("==============================")

print("Actual :", delay_label(y_true))
print("Logistic Regression :", delay_label(int(log_reg.predict(x_one)[0])))
print("Random Forest       :", delay_label(int(rf.predict(x_one)[0])))
print("Gradient Boosting   :", delay_label(int(gb.predict(x_one)[0])))