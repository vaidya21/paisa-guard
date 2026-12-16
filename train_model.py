import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from baselines import load_and_prepare_data, get_metrics

print("Loading data for Main Model...")
train_df, test_df = load_and_prepare_data()

# Realistic Pre-Transaction Features (Removing exact balance-drain simulator artifact)
REALISTIC_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "hour_of_day",
    "is_transfer_or_cashout",
    "is_zero_oldbalance",
]

X_test, y_test = test_df[REALISTIC_FEATURES], test_df["isFraud"]

# Training data ko fast aur balanced banana
fraud_train = train_df[train_df["isFraud"] == 1]
genuine_train = train_df[train_df["isFraud"] == 0].sample(n=200000, random_state=42)
train_balanced = pd.concat([fraud_train, genuine_train]).sample(frac=1, random_state=42)

results = []

# 1. Baseline 1: Rule-Based
rule_preds = ((test_df["is_transfer_or_cashout"] == 1) & (test_df["amount"] > 200000)).astype(float)
results.append(get_metrics("Baseline 1: Rule-Based", y_test, rule_preds))

# 2. Main Model: Random Forest (Realistic Pre-Txn Features)
print("\nTraining Main Random Forest (Realistic Features)...")
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)
rf.fit(train_balanced[REALISTIC_FEATURES], train_balanced["isFraud"])
rf_probs = rf.predict_proba(X_test)[:, 1]
results.append(get_metrics("Main Model: Random Forest", y_test, rf_probs))

# 3. Ablation / Simulator Artifact Check (With exact balance ratio)
ARTIFACT_FEATURES = REALISTIC_FEATURES + ["amount_to_balance_ratio"]
rf_art = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
rf_art.fit(train_balanced[ARTIFACT_FEATURES], train_balanced["isFraud"])
art_probs = rf_art.predict_proba(test_df[ARTIFACT_FEATURES])[:, 1]
results.append(get_metrics("Ablation: With Balance Ratio", y_test, art_probs))

# 4. Trap Experiment (With Leaky Post-Transaction Balance)
LEAKY_FEATURES = REALISTIC_FEATURES + ["newbalanceOrig"]
rf_leaky = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
rf_leaky.fit(train_balanced[LEAKY_FEATURES], train_balanced["isFraud"])
leaky_probs = rf_leaky.predict_proba(test_df[LEAKY_FEATURES])[:, 1]
results.append(get_metrics("TRAP: Leaky newbalanceOrig", y_test, leaky_probs))

# Save Model & Artifacts
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/rf_model.joblib")
pd.DataFrame(results).to_csv("models/eval_results.csv", index=False)

# Website simulator ke liye 500 test rows save kar rahe hain
demo_frauds = test_df[test_df["isFraud"] == 1].sample(n=100, random_state=42)
demo_safe = test_df[test_df["isFraud"] == 0].sample(n=400, random_state=42)
demo_data = pd.concat([demo_frauds, demo_safe]).sample(frac=1, random_state=42)
demo_data.to_csv("models/demo_test_sample.csv", index=False)

# Cost Curve ke liye test predictions save karna
test_preds_df = pd.DataFrame({
    "isFraud": y_test.values,
    "amount": test_df["amount"].values,
    "rf_prob": rf_probs
})
test_preds_df.to_csv("models/test_predictions.csv", index=False)

print("\nSaved realistic model, eval_results.csv, and test artifacts in 'models/' folder!")
