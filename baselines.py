import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_curve

# 1. Data Load aur Feature Engineering
def load_and_prepare_data(filepath="data/paysim.csv"):
    df = pd.read_csv(filepath)
    
    # Pre-transaction safe features
    df["hour_of_day"] = df["step"] % 24
    df["is_transfer_or_cashout"] = df["type"].isin(["TRANSFER", "CASH_OUT"]).astype(int)
    df["amount_to_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1.0)
    df["is_zero_oldbalance"] = (df["oldbalanceOrg"] == 0).astype(int)
    
    # Time-based split (Step <= 550 Train, Step > 550 Test)
    train_df = df[df["step"] <= 550].copy()
    test_df = df[df["step"] > 550].copy()
    return train_df, test_df

SAFE_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "hour_of_day",
    "is_transfer_or_cashout",
    "amount_to_balance_ratio",
    "is_zero_oldbalance",
]

# Evaluation function (PR-AUC aur Recall @ 1% FPR)
def get_metrics(model_name, y_true, y_probs):
    pr_auc = average_precision_score(y_true, y_probs)
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    # Jab false positive rate 1% (0.01) ya usse kam ho, tab kitne % fraud pakde gaye
    recall_1pct = tpr[fpr <= 0.01][-1] if np.any(fpr <= 0.01) else 0.0
    print(f"{model_name:32s} | PR-AUC: {pr_auc:.4f} | Recall @ 1% FPR: {recall_1pct:.4f}")
    return {"Model": model_name, "PR-AUC": round(pr_auc, 4), "Recall @ 1% FPR": round(recall_1pct, 4)}

if __name__ == "__main__":
    print("Loading data for baselines...")
    train_df, test_df = load_and_prepare_data()
    
    X_train, y_train = train_df[SAFE_FEATURES], train_df["isFraud"]
    X_test, y_test = test_df[SAFE_FEATURES], test_df["isFraud"]

    # Baseline 1: Rule-Based (Bina ML ke simple bank rule)
    # Rule: Agar TRANSFER/CASH_OUT hai aur amount 2 lakh se zyada hai toh fraud maano
    rule_preds = ((test_df["is_transfer_or_cashout"] == 1) & (test_df["amount"] > 200000)).astype(float)
    get_metrics("Baseline 1: Rule-Based", y_test, rule_preds)

    # Baseline 2: Logistic Regression (Simple Linear ML)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_probs = lr.predict_proba(X_test_scaled)[:, 1]
    get_metrics("Baseline 2: Logistic Regression", y_test, lr_probs)
