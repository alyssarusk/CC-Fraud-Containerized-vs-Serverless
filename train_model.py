"""
Credit Card Fraud Detection - Model Training Script
====================================================
Trains a Random Forest classifier using scikit-learn.

Outputs:
  model.joblib   — serialized Random Forest classifier
  scaler.joblib  — fitted StandardScaler (for Amount/Time features)
  model_info.json — metadata about the trained model

Expected dataset columns:
  Time, V1-V28, Amount, Class (0 = legitimate, 1 = fraud)

Usage:
  python train_model.py --data creditcard.csv
  python train_model.py --data creditcard.csv --output ./artifacts
"""

import argparse
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


###
# Configuration
###
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Random Forest hyperparameters
# 100 trees: strong performance without making the artifact unnecessarily large
# (important for serverless cold-start — fewer trees = smaller model file)
N_ESTIMATORS = 100
MAX_DEPTH = None  # grow full trees; the ensemble handles overfitting
N_JOBS = -1    # use all available CPU cores during training


###
# Step 1: Load Data
###
def load_data(path: str) -> pd.DataFrame:
    print(f"\n[1/6] Loading dataset from: {path}")
    df = pd.read_csv(path)

    required_cols = {"Time", "Amount", "Class"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    fraud_count = int(df["Class"].sum())
    total = len(df)
    fraud_pct = fraud_count / total * 100

    print(f"      Rows: {total:,}  |  Fraud: {fraud_count:,} ({fraud_pct:.4f}%)")
    return df


###
# Step 2: Preprocess
###
def preprocess(df: pd.DataFrame):
    """
    Scale Amount and Time — V1-V28 are already PCA-transformed in this dataset.
    Drop the originals after scaling to avoid leaking raw values.
    """
    print("\n[2/6] Preprocessing features")

    scaler = StandardScaler()

    df = df.copy()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Time_scaled"] = scaler.fit_transform(df[["Time"]])
    df.drop(columns=["Amount", "Time"], inplace=True)

    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].values
    y = df["Class"].values

    print(f"      Feature matrix shape: {X.shape}")
    print(f"      Feature columns: Time_scaled, Amount_scaled, V1–V28")

    return X, y, scaler, feature_cols


###
# Step 3: Train / Test Split
###
def split_data(X, y):
    print(f"\n[3/6] Splitting data  (test size = {TEST_SIZE}, "
          f"stratified to preserve fraud ratio)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,          # preserve class ratio in both splits
    )

    print(f"      Train: {X_train.shape[0]:,} samples  |  "
          f"Test: {X_test.shape[0]:,} samples")
    print(f"      Train fraud count: {y_train.sum():,}  |  "
          f"Test fraud count: {y_test.sum():,}")

    return X_train, X_test, y_train, y_test


###
# Step 4: SMOTE (applied ONLY to training set)
###
def apply_smote(X_train, y_train):
    """
    SMOTE generates synthetic minority-class (fraud) samples by interpolating
    between existing fraud transactions and their nearest neighbours.

    IMPORTANT: We apply SMOTE after the train/test split. Applying it before
    would cause data leakage — synthetic samples derived from test-set points
    would inflate evaluation metrics artificially.
    """
    print("\n[4/6] Applying SMOTE to training set only")
    print(f"      Before — Legitimate: {(y_train == 0).sum():,}  |  "
          f"Fraud: {(y_train == 1).sum():,}")

    smote = SMOTE(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"      After  — Legitimate: {(y_resampled == 0).sum():,}  |  "
          f"Fraud: {(y_resampled == 1).sum():,}")

    return X_resampled, y_resampled


###
# Step 5: Train Model
###
def train_model(X_train, y_train) -> RandomForestClassifier:
    print(f"\n[5/6] Training Random Forest  "
          f"(n_estimators={N_ESTIMATORS}, max_depth={MAX_DEPTH})")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        class_weight="balanced",  # secondary guard against imbalance
    )

    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"      Training complete in {elapsed:.1f}s")
    return model, elapsed


###
# Step 6: Evaluate
###
def evaluate(model, X_test, y_test) -> dict:
    print("\n[6/6] Evaluating on held-out test set")

    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    auc_roc = roc_auc_score(y_test, y_pred_prob)
    auc_pr = average_precision_score(y_test, y_pred_prob)  # AUC-PR: better for extreme imbalance
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n      AUC-ROC : {auc_roc:.4f}")
    print(f"      AUC-PR  : {auc_pr:.4f}   (precision-recall; better metric for severe imbalance)")
    print(f"      F1 Score: {f1:.4f}")
    print(f"      Precision: {prec:.4f}  |  Recall: {rec:.4f}")
    print(f"\n      Confusion Matrix:")
    print(f"        TN={cm[0,0]:,}  FP={cm[0,1]:,}")
    print(f"        FN={cm[1,0]:,}  TP={cm[1,1]:,}")
    print(f"\n      Full Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))

    return {
        "auc_roc":   round(auc_roc, 4),
        "auc_pr":    round(auc_pr, 4),
        "f1":        round(f1, 4),
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "confusion_matrix": cm.tolist(),
    }


###
# Save Artifacts
###
def save_artifacts(model, scaler, feature_cols, metrics, training_time, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, "model.joblib")
    scaler_path = os.path.join(output_dir, "scaler.joblib")
    info_path = os.path.join(output_dir, "model_info.json")

    joblib.dump(model,  model_path,  compress=3)  # compress=3 keeps file small for deployment
    joblib.dump(scaler, scaler_path, compress=3)

    model_info = {
        "algorithm":       "RandomForestClassifier",
        "framework":       "scikit-learn",
        "n_estimators":    N_ESTIMATORS,
        "max_depth":       str(MAX_DEPTH),
        "class_weight":    "balanced",
        "smote_applied":   True,
        "feature_columns": feature_cols,
        "training_time_s": round(training_time, 2),
        "metrics":         metrics,
    }

    with open(info_path, "w") as f:
        json.dump(model_info, f, indent=2)

    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)

    print(f"\n{'='*55}")
    print(f"  Artifacts saved to: {output_dir}/")
    print(f"    model.joblib      ({model_size_mb:.1f} MB)")
    print(f"    scaler.joblib")
    print(f"    model_info.json")
    print(f"{'='*55}\n")

    return model_path, scaler_path, info_path


###
# Main
###
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Random Forest fraud detection model."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="creditcard.csv",
        help="Path to creditcard.csv (default: ./creditcard.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=".",
        help="Directory to save model artifacts (default: current directory)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 55)
    print("  Credit Card Fraud Detection — Model Training")
    print("=" * 55)

    df = load_data(args.data)
    X, y, scaler, feature_cols = preprocess(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)
    model, training_time = train_model(X_train_sm, y_train_sm)
    metrics = evaluate(model, X_test, y_test)

    save_artifacts(model, scaler, feature_cols, metrics, training_time, args.output)


if __name__ == "__main__":
    main()
