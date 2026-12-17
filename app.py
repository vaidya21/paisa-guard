import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from risk_engine import (
    calculate_optimal_threshold,
    compute_expected_cost_curve,
    get_top_3_reasons,
)

# Mobile-friendly page setup
st.set_page_config(
    page_title="Paisa Guard | Fraud Triage",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

REALISTIC_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "hour_of_day",
    "is_transfer_or_cashout",
    "is_zero_oldbalance",
]

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/rf_model.joblib")
    demo_df = pd.read_csv("models/demo_test_sample.csv")
    preds_df = pd.read_csv("models/test_predictions.csv")
    with open("models/drift_report.json", "r") as f:
        drift_report = json.load(f)
    return model, demo_df, preds_df, drift_report

model, demo_df, preds_df, drift_report = load_artifacts()

# Header
st.title("🛡️ Paisa Guard: Cost-Sensitive Fraud Detection")
st.caption("Real-time transaction risk scoring with dynamic business cost thresholding & drift monitoring.")

# 4 Clean Tabs (Easy to navigate on mobile)
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Simulator & Cost Slider",
    "📊 Evaluation & Cost Curve",
    "📈 Drift Monitor",
    "📋 Model Card & Limits",
])
 
# TAB 1: TRANSACTION SIMULATOR & COST SLIDER
with tab1:
    st.subheader("1. Business Cost Settings (Live Threshold)")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        cost_fn = st.slider(
            "Cost of Missed Fraud (₹)",
            min_value=1000,
            max_value=100000,
            value=20000,
            step=1000,
            help="Financial loss when a fraudulent transaction is approved.",
        )
    with col_c2:
        cost_fp = st.slider(
            "Cost of Blocking Genuine Customer (₹)",
            min_value=50,
            max_value=5000,
            value=500,
            step=50,
            help="Support cost + customer friction when a good payment is blocked.",
        )

    threshold = calculate_optimal_threshold(cost_fn, cost_fp)
    st.info(f"**Optimal Decision Threshold ($T^*$):** `{threshold:.2%}` — Transactions with risk ≥ `{threshold:.2%}` will be **BLOCKED**.")

    st.divider()
    st.subheader("2. Transaction Simulator")

    # Initialize session state for transaction values
    if "tx_type" not in st.session_state:
        st.session_state.tx_type = "TRANSFER"
        st.session_state.amount = 185000.0
        st.session_state.old_orig = 185000.0
        st.session_state.old_dest = 0.0
        st.session_state.hour = 3
        st.session_state.actual_label = "Unknown (Custom)"

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("🎲 Load Random Fraud Sample", use_container_width=True):
            sample = demo_df[demo_df["isFraud"] == 1].sample(1).iloc[0]
            st.session_state.tx_type = sample["type"]
            st.session_state.amount = float(sample["amount"])
            st.session_state.old_orig = float(sample["oldbalanceOrg"])
            st.session_state.old_dest = float(sample["oldbalanceDest"])
            st.session_state.hour = int(sample["hour_of_day"])
            st.session_state.actual_label = "🚨 Actual Fraud"
    with btn_col2:
        if st.button("✅ Load Random Genuine Sample", use_container_width=True):
            sample = demo_df[demo_df["isFraud"] == 0].sample(1).iloc[0]
            st.session_state.tx_type = sample["type"]
            st.session_state.amount = float(sample["amount"])
            st.session_state.old_orig = float(sample["oldbalanceOrg"])
            st.session_state.old_dest = float(sample["oldbalanceDest"])
            st.session_state.hour = int(sample["hour_of_day"])
            st.session_state.actual_label = "✅ Actual Genuine"

    in_col1, in_col2, in_col3 = st.columns(3)
    with in_col1:
        tx_type = st.selectbox(
            "Transaction Type",
            ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
            index=["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"].index(st.session_state.tx_type),
        )
        hour = st.slider("Hour of Day (0-23)", 0, 23, st.session_state.hour)
    with in_col2:
        amount = st.number_input("Transaction Amount (₹)", min_value=0.0, value=st.session_state.amount, step=500.0)
        old_orig = st.number_input("Sender Pre-Txn Balance (₹)", min_value=0.0, value=st.session_state.old_orig, step=500.0)
    with in_col3:
        old_dest = st.number_input("Receiver Pre-Txn Balance (₹)", min_value=0.0, value=st.session_state.old_dest, step=500.0)
        st.caption(f"Ground Truth Label: **{st.session_state.actual_label}**")

    # Prepare single feature vector
    is_tc = 1 if tx_type in ["TRANSFER", "CASH_OUT"] else 0
    is_zero = 1 if old_orig == 0 else 0

    input_dict = {
        "amount": amount,
        "oldbalanceOrg": old_orig,
        "oldbalanceDest": old_dest,
        "hour_of_day": hour,
        "is_transfer_or_cashout": is_tc,
        "is_zero_oldbalance": is_zero,
    }
    X_single = pd.DataFrame([input_dict])[REALISTIC_FEATURES]
    risk_score = float(model.predict_proba(X_single)[0, 1])

    st.divider()
    st.subheader("3. Risk Assessment & Decision")
    res_col1, res_col2, res_col3 = st.columns(3)
    res_col1.metric("Fraud Risk Score", f"{risk_score:.2%}")
    res_col2.metric("Active Threshold", f"{threshold:.2%}")

    if risk_score >= threshold:
        res_col3.error("🛑 DECISION: BLOCK")
    else:
        res_col3.success("✅ DECISION: APPROVE")

    st.markdown("**Top 3 Reasons Driving This Score:**")
    reasons = get_top_3_reasons(input_dict, risk_score)
    for i, r in enumerate(reasons, 1):
        st.write(f"**{i}.** {r}")

# TAB 2: EVALUATION & EXPECTED COST CURVE

with tab2:
    st.subheader("Honest Chronological Test Set Evaluation (Steps 551–743)")
    st.write("Evaluated strictly on future transactions (`196,601` rows, `2,148` frauds) without post-transaction balance leakage.")

    eval_table = pd.DataFrame([
        {"Model": "Baseline 1: Business Rule (TRANSFER/CASH_OUT > 2L)", "PR-AUC": 0.0314, "Recall @ 1% FPR": 0.0000, "Notes": "Too many false alarms"},
        {"Model": "Baseline 2: Logistic Regression (Balanced)", "PR-AUC": 0.4355, "Recall @ 1% FPR": 0.4348, "Notes": "Linear boundary misses non-linear rules"},
        {"Model": "Main Model: Random Forest (Pre-Txn Features)", "PR-AUC": 0.9039, "Recall @ 1% FPR": 0.9376, "Notes": "Production-safe, realistic features"},
        {"Model": "Ablation: With Exact Balance Ratio (Simulator Artifact)", "PR-AUC": 0.9999, "Recall @ 1% FPR": 1.0000, "Notes": "Exploits PaySim exact account-drain rule"},
        {"Model": "TRAP: With Leaky Post-Txn Balance (newbalanceOrig)", "PR-AUC": 0.9168, "Recall @ 1% FPR": 0.9530, "Notes": "Invalid in real life (unavailable pre-txn)"},
    ])
    st.dataframe(eval_table, use_container_width=True, hide_index=True)

    st.subheader("Expected Financial Loss Curve (Test Set)")
    cost_df = compute_expected_cost_curve(
        preds_df["isFraud"].values,
        preds_df["rf_prob"].values,
        cost_fn,
        cost_fp,
    )
    current_preds = (preds_df["rf_prob"].values >= threshold).astype(int)
    fn_curr = np.sum((preds_df["isFraud"].values == 1) & (current_preds == 0))
    fp_curr = np.sum((preds_df["isFraud"].values == 0) & (current_preds == 1))
    current_loss = (fn_curr * cost_fn) + (fp_curr * cost_fp)

    st.write(
        f"At current threshold **`{threshold:.2%}`** ($C_{{FN}}=₹{cost_fn:,}$, $C_{{FP}}=₹{cost_fp:,}$): "
        f"**Missed Frauds:** `{fn_curr}` | **False Blocks:** `{fp_curr}` | **Total Expected Loss:** `₹{current_loss:,.0f}`"
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cost_df["Threshold"],
        y=cost_df["Expected_Loss"],
        mode="lines",
        name="Total Expected Loss (₹)",
        line=dict(color="#1f77b4", width=3),
    ))
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Active T* = {threshold:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(
        xaxis_title="Decision Threshold",
        yaxis_title="Expected Loss on Test Window (₹)",
        height=380,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

# TAB 3: DATA DRIFT & RETRAINING ALERT

with tab3:
    st.subheader("Production Drift Monitor (Train vs. Recent Window)")

    if drift_report.get("retrain_alert"):
        st.error(f"🚨 **RETRAINING TRIGGER FIRED:** {drift_report['alert_reason']}")
    else:
        st.success(f"✅ **STABLE:** {drift_report['alert_reason']}")

    d_col1, d_col2, d_col3 = st.columns(3)
    d_col1.metric(
        "Fraud Rate Shift",
        f"{drift_report['test_fraud_rate_pct']}%",
        delta=f"+{drift_report['test_fraud_rate_pct'] - drift_report['train_fraud_rate_pct']:.3f}% vs Train",
        delta_color="inverse",
    )
    d_col2.metric(
        "Avg Txn Amount",
        f"₹{drift_report['test_avg_amount']:,.0f}",
        delta=f"₹{drift_report['test_avg_amount'] - drift_report['train_avg_amount']:,.0f} vs Train",
    )
    d_col3.metric(
        "Hour-of-Day PSI",
        f"{drift_report['psi_hour_of_day']}",
        delta="Moderate Shift (>0.1)" if drift_report["psi_hour_of_day"] > 0.1 else "Stable",
        delta_color="off",
    )

    psi_df = pd.DataFrame([
        {"Feature": "amount", "PSI Score": drift_report["psi_amount"], "Status": "Stable (< 0.10)"},
        {"Feature": "oldbalanceOrg", "PSI Score": drift_report["psi_oldbalanceOrg"], "Status": "Stable (< 0.10)"},
        {"Feature": "hour_of_day", "PSI Score": drift_report["psi_hour_of_day"], "Status": "Moderate Drift (0.10 - 0.25)"},
    ])
    st.dataframe(psi_df, use_container_width=True, hide_index=True)
    st.caption("Note: Even when feature PSI appears low, concept drift (11.1x fraud rate spike in final days) requires scheduled retraining.")

# TAB 4: LIMITATIONS & MODEL CARD

with tab4:
    st.subheader("Model Card & Known Limitations")
    st.markdown("""
    **Model Architecture:** Balanced Random Forest (`100` trees, `max_depth=12`) trained on chronological steps `1–550` of PaySim.

    #### ⚠️ When This Tool Is Likely To Be Wrong (Limitations)
    1. **Synthetic Dataset Artifacts (PaySim):** PaySim is simulated mobile-money data based on an African mobile money service. In this simulator, 100% of frauds occur only in `TRANSFER` and `CASH_OUT` transactions. Real-world Indian UPI/card fraud also occurs in `PAYMENT` (merchant QR scams, collect requests).
    2. **No User Behavioral History:** Because raw PaySim lacks device IDs, IP locations, or rolling 1-hour transaction velocity per user, the model cannot detect rapid micro-transactions (structuring/smurfing) or new-device account takeovers.
    3. **Severe Concept Drift Sensitivity:** In the test window (steps 551–743), the fraud rate increased 11x compared to training. Static probability thresholds become suboptimal under sudden fraud waves unless paired with dynamic cost thresholding and frequent retraining.
    4. **Zero-Balance Edge Cases:** Legitimate users making transfers right after receiving funds or from linked overdraft accounts may receive elevated risk scores if `oldbalanceOrg` is zero.
    """)
