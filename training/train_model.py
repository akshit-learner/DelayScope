"""
Flight Delay Predictor — training script (v2, "pro" edition)
==============================================================
Adds what a senior reviewer would actually ask for:
  - a majority-class baseline (so accuracy numbers mean something)
  - a simple Logistic Regression baseline (so "XGBoost" isn't assumed better)
  - class-imbalance handling via scale_pos_weight
  - precision/recall/F1 for the DELAYED class specifically (not just accuracy)
  - confusion matrix + ROC curve data, saved for the dashboard
  - gain-based feature importance, saved for the dashboard
Everything is saved to disk so the Streamlit dashboard can display it
without retraining. No MLflow / S3 / Docker required.
"""

import json
import pickle
import zipfile
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
)

DATA_DIR = "data"
CARRIER_LOOKUP = f"{DATA_DIR}/L_UNIQUE_CARRIERS.csv"

CATEGORICAL = ["AIRLINE", "ORIGIN", "DEST"]
NUMERICAL = [
    "CRS_ELAPSED_TIME",
    "DAY_OF_MONTH_SIN", "DAY_OF_MONTH_COS",
    "DAY_OF_WEEK_SIN", "DAY_OF_WEEK_COS",
    "CRS_DEP_TIME_MINUTES_SIN", "CRS_DEP_TIME_MINUTES_COS",
    "CRS_ARR_TIME_MINUTES_SIN", "CRS_ARR_TIME_MINUTES_COS",
]


def read_data(file_path, carrier_lookup_path=CARRIER_LOOKUP):
    with zipfile.ZipFile(file_path, "r") as z:
        csv_name = [f for f in z.namelist() if f.endswith(".csv") and not f.startswith("__MACOSX/")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f)

    carriers = pd.read_csv(carrier_lookup_path)
    df = df.merge(carriers, left_on=["OP_UNIQUE_CARRIER"], right_on=["Code"]).rename(
        columns={"Description": "AIRLINE"}
    )
    cols = [
        "DAY_OF_MONTH", "DAY_OF_WEEK", "AIRLINE", "ORIGIN", "DEST",
        "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME", "DISTANCE",
        "ARR_DELAY", "ARR_DEL15",
    ]
    return df[cols].dropna(subset=["ARR_DELAY", "ARR_DEL15"])


def time_to_minutes(int_time):
    s = str(int(int_time)).zfill(4)
    return int(s[:-2]) * 60 + int(s[-2:])


def cyclical(df, col, max_val):
    df[f"{col}_SIN"] = np.sin(2 * np.pi * df[col] / max_val)
    df[f"{col}_COS"] = np.cos(2 * np.pi * df[col] / max_val)
    return df


def feature_engineering(df):
    X = df.drop(["ARR_DEL15"], axis=1).copy()
    y = df["ARR_DEL15"].values

    X["CRS_DEP_TIME_MINUTES"] = X["CRS_DEP_TIME"].apply(time_to_minutes)
    X["CRS_ARR_TIME_MINUTES"] = X["CRS_ARR_TIME"].apply(time_to_minutes)

    X = cyclical(X, "DAY_OF_MONTH", 31)
    X = cyclical(X, "DAY_OF_WEEK", 7)
    X = cyclical(X, "CRS_DEP_TIME_MINUTES", 1440)
    X = cyclical(X, "CRS_ARR_TIME_MINUTES", 1440)

    X.drop(
        ["DISTANCE", "ARR_DELAY", "DAY_OF_MONTH", "DAY_OF_WEEK",
         "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES"],
        axis=1, inplace=True,
    )
    return X, y


def evaluate(name, y_true, y_pred_proba, threshold=0.5):
    y_pred = (y_pred_proba >= threshold).astype(int)
    return {
        "name": name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_delayed": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall_delayed": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_delayed": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_pred_proba), 4),
    }


def main():
    print("Reading data...")
    train_raw = read_data(f"{DATA_DIR}/july_2023.csv.zip")
    val_raw = read_data(f"{DATA_DIR}/august_2023.csv.zip")

    print("Engineering features...")
    X_train_raw, y_train = feature_engineering(train_raw)
    X_val_raw, y_val = feature_engineering(val_raw)

    dv = DictVectorizer()
    train_dicts = X_train_raw[CATEGORICAL + NUMERICAL].to_dict(orient="records")
    val_dicts = X_val_raw[CATEGORICAL + NUMERICAL].to_dict(orient="records")
    X_train = dv.fit_transform(train_dicts)
    X_val = dv.transform(val_dicts)

    class_balance = {
        "pct_delayed_train": round(float(y_train.mean()), 4),
        "pct_delayed_val": round(float(y_val.mean()), 4),
    }
    print(f"Class balance — delayed share: train={class_balance['pct_delayed_train']:.1%}, "
          f"val={class_balance['pct_delayed_val']:.1%}")

    results = []

    # ---- Baseline 1: majority class (always predict "on time") ----
    majority_pred = np.zeros_like(y_val, dtype=float)
    results.append(evaluate("Majority-class baseline", y_val, majority_pred))

    # ---- Baseline 2: Logistic Regression ----
    print("Training Logistic Regression baseline...")
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
    logreg.fit(X_train, y_train)
    logreg_proba = logreg.predict_proba(X_val)[:, 1]
    results.append(evaluate("Logistic Regression", y_val, logreg_proba))

    # ---- Main model: XGBoost with class-imbalance handling ----
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f"scale_pos_weight = {scale_pos_weight:.3f} (train neg={neg}, pos={pos})")

    train = xgb.DMatrix(X_train, label=y_train, feature_names=dv.get_feature_names_out().tolist())
    valid = xgb.DMatrix(X_val, label=y_val, feature_names=dv.get_feature_names_out().tolist())

    params = {
        "max_depth": 6,
        "learning_rate": 0.1,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "scale_pos_weight": scale_pos_weight,
        "seed": 42,
    }

    print("Training XGBoost model...")
    booster = xgb.train(
        params=params, dtrain=train, num_boost_round=200,
        evals=[(valid, "validation")], early_stopping_rounds=20, verbose_eval=25,
    )
    xgb_proba = booster.predict(valid)
    results.append(evaluate("XGBoost (this model)", y_val, xgb_proba))

    print("\nModel comparison:")
    for r in results:
        print(f"  {r['name']:<28} acc={r['accuracy']:.3f}  "
              f"prec(delay)={r['precision_delayed']:.3f}  rec(delay)={r['recall_delayed']:.3f}  "
              f"f1(delay)={r['f1_delayed']:.3f}  auc={r['roc_auc']:.3f}")

    # ---- Confusion matrix + ROC curve for the deployed (XGBoost) model ----
    xgb_pred_class = (xgb_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_val, xgb_pred_class).tolist()
    fpr, tpr, _ = roc_curve(y_val, xgb_proba)
    roc_points = list(zip(
        np.round(fpr[::max(1, len(fpr) // 200)], 4).tolist(),
        np.round(tpr[::max(1, len(fpr) // 200)], 4).tolist(),
    ))

    # ---- Feature importance (gain-based) ----
    importance = booster.get_score(importance_type="gain")
    importance_df = (
        pd.Series(importance).sort_values(ascending=False).head(20)
        .rename_axis("feature").reset_index(name="gain")
    )

    # ---- Save everything ----
    with open("model.pkl", "wb") as f:
        pickle.dump(booster, f)
    with open("dv.pkl", "wb") as f:
        pickle.dump(dv, f)

    metrics = {
        "class_balance": class_balance,
        "scale_pos_weight": round(float(scale_pos_weight), 3),
        "model_comparison": results,
        "confusion_matrix": {"labels": ["On time", "Delayed"], "matrix": cm},
        "roc_curve": roc_points,
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "trained_on": "July 2023 (train) / August 2023 (validation) — BTS on-time performance data",
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    importance_df.to_csv("feature_importance.csv", index=False)

    train_raw.sample(min(50000, len(train_raw)), random_state=42).to_csv("reference_sample.csv", index=False)

    airlines = sorted(train_raw["AIRLINE"].unique().tolist())
    airports = sorted(set(train_raw["ORIGIN"].unique()) | set(train_raw["DEST"].unique()))
    with open("options.pkl", "wb") as f:
        pickle.dump({"airlines": airlines, "airports": airports}, f)

    print("\nSaved: model.pkl, dv.pkl, options.pkl, metrics.json, feature_importance.csv, reference_sample.csv")


if __name__ == "__main__":
    main()
