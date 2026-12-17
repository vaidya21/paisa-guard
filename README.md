# 🛡️ Paisa Guard: Cost-Sensitive Fraud Detection (A3)

**Live Demo:** [https://paisa-guard.streamlit.app/](YOUR-LIVE-STREAMLIT-URL)\
*(Note: Hosted on Streamlit Community Cloud free tier; if the app is asleep, it takes \~20–30 seconds to wake up. No login required and optimized for mobile viewing.)*

---

## 1. Problem Statement & Approach

In real-world payment systems, fraud is extremely rare (\~0.13% in PaySim) and misclassifications have asymmetric financial costs: missing a fraudulent transaction costs far more than temporarily blocking a genuine customer. A bank needs both a reliable risk model and an explicit decision rule—not just an accuracy score.

**Paisa Guard** pairs a leakage-free **Random Forest classifier** with:

* A **Bayes-optimal cost slider** ($T^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$) that dynamically shifts the decision threshold and updates expected financial loss live.
* Plain-English **Top-3 risk reasons** explaining each transaction score.
* A **Data Drift & Retraining Alert Panel** comparing training vs. recent test windows.
* A built-in **Limitations / Model Card** tab inside the web application.

### How We Handled The Data Traps

1. **Time-Based Split (No Future Leakage):** A random split lets the model peek at future fraud patterns. We sorted strictly by `step` (1 step = 1 hour) and split chronologically:
   * **Train:** `step <= 550` (`6,166,019` rows, `6,065` frauds — `0.0984%` fraud rate)
   * **Test:** `step > 550` (`196,601` rows, `2,148` frauds — `1.0926%` fraud rate)
2. **Post-Transaction Balance Leakage Removed:** In PaySim, `newbalanceOrig` and `newbalanceDest` leak the label because fraudulent transfers often drain the account to zero. Since post-transaction balances do not exist at authorization time, both columns were strictly dropped from the main model.
3. **Simulator Artifact Isolation:** We discovered that PaySim's simulator drains the exact sender balance during fraud (`amount == oldbalanceOrg`). Including an exact balance-drain ratio inflated PR-AUC to `0.9999`. We excluded this artifact from the production feature set to report realistic performance.

---

## 2. How to Run Locally (3 Commands)

*(Large datasets are excluded from the repository; run the download script if retraining from scratch.)*

```bash
git clone https://github.com/vaidya21/paisa-guard.git && cd paisa-guard
pip install -r requirements.txt
python -m streamlit run app.py
```

**To download data and reproduce training from scratch:**

```bash
python download_data.py
python baselines.py
python train_model.py
python drift_monitor.py
```

---

## 3. Honest Evaluation Table (Held-Out Chronological Test Set: Steps 551–743)

Evaluated strictly on `196,601` future transactions (`2,148` frauds). Accuracy is intentionally omitted due to severe class imbalance.

| Model | PR-AUC | Recall @ 1% FPR | Notes |
| :--- | :---: | :---: | :--- |
| **Baseline 1: Business Rule** (`TRANSFER`/`CASH_OUT` > ₹2L) | `0.0314` | `0.0000` | Excessive false alarms |
| **Baseline 2: Logistic Regression** (Balanced) | `0.4355` | `0.4348` | Linear boundary misses non-linear interactions |
| **Main Model: Random Forest** (Safe Pre-Txn Features) | **`0.9039`** | **`0.9376`** | Production-safe, realistic pre-transaction features |
| *Ablation: With Exact Balance Ratio* | *0.9999* | *1.0000* | *Exploits PaySim exact account-drain artifact* |
| *Trap Check: With Leaky `newbalanceOrig`* | *0.9168* | *0.9530* | *Invalid in production (unavailable pre-txn)* |

---

## 4. Drift & Retraining Alert Summary

Comparing **Train (`Steps 1–550`)** vs. **Test (`Steps 551–743`)**:

* **Fraud Rate Shift:** `0.0984%` → `1.0926%` (**11.1x increase** — severe concept/label drift)
* **Average Transaction Amount:** `₹180,169.85` → `₹170,203.75`
* **Feature PSI (Population Stability Index):**
  * `amount`: `0.0055` (Stable `< 0.10`)
  * `oldbalanceOrg`: `0.0124` (Stable `< 0.10`)
  * `hour_of_day`: `0.1892` (Moderate drift `0.10 – 0.25`)
* **Automated Retraining Trigger (Stretch Goal):** `FIRED` (`retrain_alert: true`) due to the 11.1x fraud-rate surge.

---

## 5. What Failed (Honest Engineering Notes)

1. **Naive Balance-Drain Ratio (`amount / oldbalanceOrg`):** Our first engineered ratio pushed PR-AUC to `0.9999`. Investigating why revealed it exploited a PaySim simulation rule rather than genuine banking behavior, so we removed it from the main model and logged it as an ablation.
2. **Feature-Only Drift Monitoring:** Feature PSI for `amount` (`0.0055`) and `oldbalanceOrg` (`0.0124`) looked completely stable in the test window, yet the actual fraud rate jumped **11.1x**. Relying solely on feature PSI failed to detect severe concept drift, which led us to add explicit fraud-rate shift triggers.
3. **Static Thresholding (`0.50`):** Using a fixed `0.50` probability cutoff resulted in higher expected financial loss under asymmetric business costs compared to the dynamic Bayes-optimal threshold.
4. **Deployment Version Mismatch:** Unpinned dependencies in `requirements.txt` initially caused a `joblib.load()` unpickling `TypeError` on Streamlit Cloud due to a `scikit-learn` `Tree` version mismatch. Resolved by pinning exact versions (`scikit-learn==1.8.0`, `numpy==2.5.3`, `joblib==1.5.3`).

---

## 6. Limitations & Model Card

A full **Limitations / Model Card** tab is built directly inside the live webpage. Key constraints:

* **Synthetic Data Artifacts:** PaySim is simulated mobile-money data where 100% of frauds occur only in `TRANSFER` and `CASH_OUT`. Real-world Indian UPI/card fraud also occurs in `PAYMENT` (merchant QR scams, collect requests).
* **No User Behavioral History:** Because raw PaySim lacks device IDs, IP addresses, or rolling per-user velocity features, the model cannot detect structuring/smurfing or new-device takeovers.
* **Zero-Balance Edge Cases:** Legitimate users making transfers immediately after receiving funds or from overdraft accounts may receive elevated risk scores when `oldbalanceOrg == 0`.

---

## 7. Repository Structure

```text
paisa-guard/
├── day1_eda.ipynb          # EDA, leakage identification & chronological split verification
├── download_data.py        # PaySim dataset download script (CSV is gitignored)
├── baselines.py            # Rule-based & Logistic Regression baselines + PR-AUC/FPR metrics
├── train_model.py          # Realistic Random Forest training & leakage/artifact ablation
├── risk_engine.py          # Bayes-optimal cost threshold, loss curve & top-3 reasons
├── drift_monitor.py        # PSI calculation & automated retraining trigger logic
├── app.py                  # Mobile-responsive 4-tab Streamlit web application
├── models/                 # Saved model, evaluation table, drift report & demo test sample
└── requirements.txt        # Pinned dependencies for reproducible deployment
```

---

## 8. AI Usage Disclosure

* **Tools Used:** Google Gemini was used as a collaborative assistant for structuring the 5-day workflow, scaffolding boilerplate code for the Streamlit 4-tab UI and Plotly cost-curve chart, and troubleshooting the `scikit-learn` version mismatch during Streamlit Cloud deployment.
* **Human Verification & Ownership:** All exploratory data analysis (`day1_eda.ipynb`), identification of PaySim post-transaction balance leakage and simulator artifacts, chronological split verification, model training, Git commit history, and live mobile testing were executed and verified directly by the author.