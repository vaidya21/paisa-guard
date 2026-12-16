import numpy as np
import pandas as pd

def calculate_optimal_threshold(cost_missed_fraud: float, cost_false_block: float) -> float:
    """
    Optimal Bayes threshold:
    Block tabhi karo jab P(Fraud) * C_FN > (1 - P(Fraud)) * C_FP
    """
    if cost_missed_fraud + cost_false_block == 0:
        return 0.5
    return cost_false_block / (cost_false_block + cost_missed_fraud)

def compute_expected_cost_curve(y_true, y_probs, cost_missed_fraud: float, cost_false_block: float):
    """0.01 se 0.99 tak har threshold par total financial loss calculate karta hai."""
    thresholds = np.linspace(0.01, 0.99, 50)
    losses = []
    for t in thresholds:
        preds = (y_probs >= t).astype(int)
        fn = np.sum((y_true == 1) & (preds == 0))  # Missed frauds
        fp = np.sum((y_true == 0) & (preds == 1))  # Genuine customers blocked
        total_loss = (fn * cost_missed_fraud) + (fp * cost_false_block)
        losses.append(total_loss)
    return pd.DataFrame({"Threshold": thresholds, "Expected_Loss": losses})

def get_top_3_reasons(tx_row: dict, risk_score: float) -> list:
    """
    Transaction ke features dekh kar top 3 simple, human-readable reasons deta hai.
    """
    reasons = []

    # 1. Transaction Type check
    if tx_row["is_transfer_or_cashout"] == 1:
        reasons.append((3, "High-risk transaction type (TRANSFER or CASH_OUT — 100% of PaySim frauds occur here)."))
    else:
        reasons.append((3, "Low-risk transaction type (PAYMENT/CASH_IN/DEBIT rarely involve account takeover)."))

    # 2. Amount vs Account Balance check
    amount = tx_row["amount"]
    old_bal = tx_row["oldbalanceOrg"]
    if old_bal > 0 and abs(amount - old_bal) / old_bal < 0.05:
        reasons.append((2.5, f"Amount (₹{amount:,.0f}) nearly drains the entire sender balance (₹{old_bal:,.0f})."))
    elif amount > 200000:
        reasons.append((2.0, f"Large transaction amount (₹{amount:,.0f}) exceeds standard ₹2,00,000 alert threshold."))
    else:
        reasons.append((1.0, f"Moderate transaction amount (₹{amount:,.0f}) within normal range."))

    # 3. Zero Balance & Time of Day check
    if tx_row["is_zero_oldbalance"] == 1 and amount > 0:
        reasons.append((2.2, "Sender account shows ₹0 pre-transaction balance despite initiating a transfer."))
    elif tx_row["hour_of_day"] in [0, 1, 2, 3, 4, 5]:
        reasons.append((1.8, f"Unusual late-night transaction hour ({int(tx_row['hour_of_day'])}:00 hrs)."))
    else:
        reasons.append((1.2, f"Transaction occurred during standard hours ({int(tx_row['hour_of_day'])}:00 hrs) with valid sender balance."))

    # Top 3 reasons sort karke return karo
    reasons.sort(key=lambda x: x[0], reverse=True)
    return [r[1] for r in reasons[:3]]
