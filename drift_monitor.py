import json
import numpy as np
import pandas as pd
from baselines import load_and_prepare_data

def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) calculate karta hai."""
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 3:
        return 0.0

    expected_counts = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_counts = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    # Zero division se bachne ke liye small epsilon
    expected_counts = np.clip(expected_counts, 1e-4, None)
    actual_counts = np.clip(actual_counts, 1e-4, None)

    psi = np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts))
    return float(round(psi, 4))

def generate_drift_report():
    print("Calculating Data Drift between Train (Steps 1-550) and Test (Steps 551-743)...")
    train_df, test_df = load_and_prepare_data()

    report = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_fraud_rate_pct": round(float(train_df["isFraud"].mean() * 100), 4),
        "test_fraud_rate_pct": round(float(test_df["isFraud"].mean() * 100), 4),
        "train_avg_amount": round(float(train_df["amount"].mean()), 2),
        "test_avg_amount": round(float(test_df["amount"].mean()), 2),
        "psi_amount": calculate_psi(train_df["amount"].values, test_df["amount"].values),
        "psi_oldbalanceOrg": calculate_psi(train_df["oldbalanceOrg"].values, test_df["oldbalanceOrg"].values),
        "psi_hour_of_day": calculate_psi(train_df["hour_of_day"].values, test_df["hour_of_day"].values),
    }

    # Stretch Goal: Retraining Trigger Logic
    max_psi = max(report["psi_amount"], report["psi_oldbalanceOrg"])
    fraud_shift = report["test_fraud_rate_pct"] / max(report["train_fraud_rate_pct"], 1e-5)

    if max_psi > 0.25 or fraud_shift > 3.0:
        report["retrain_alert"] = True
        report["alert_reason"] = (
            f"Severe drift detected! Fraud rate jumped from {report['train_fraud_rate_pct']}% "
            f"to {report['test_fraud_rate_pct']}% ({fraud_shift:.1f}x increase) and max PSI = {max_psi}."
        )
    else:
        report["retrain_alert"] = False
        report["alert_reason"] = "Feature distributions remain within acceptable stability bounds."

    with open("models/drift_report.json", "w") as f:
        json.dump(report, f, indent=4)

    print("Drift report saved to models/drift_report.json:")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    generate_drift_report()
