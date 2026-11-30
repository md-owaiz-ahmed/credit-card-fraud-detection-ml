# Credit Card Fraud Detection

**Live Demo:** [Test the App on Streamlit](https://credit-card-fraud-detection-ml-uywew5oz4hzdv4ktyp64xs.streamlit.app/)

An end-to-end machine learning project that detects fraudulent credit card transactions on a highly imbalanced dataset (0.17% fraud rate) and wraps the winning model in an interactive Streamlit web app.

## Key Highlights & Engineering Decisions
- **Prevented Data Leakage:** Performed a stratified 80/20 train-test split first and fitted `RobustScaler` strictly on `X_train` before transforming `X_test`.
- **Handled Extreme Class Imbalance (577:1):** Compared baseline Logistic Regression, SMOTE oversampling, balanced Random Forest, and cost-sensitive XGBoost (`scale_pos_weight`).
- **Used PR-AUC Over Accuracy:** Evaluated models using Precision-Recall AUC instead of Accuracy (since predicting all normal gives 99.83% accuracy while catching 0 frauds).
- **Threshold Tuning:** Lowered XGBoost's probability threshold from `0.50` to `0.30`, catching **85% of all frauds (83/98)** with **84% precision** (only 16 false alarms out of 56,864 normal transactions).

## Model Comparison (Untouched Test Set)
| Model & Threshold | Fraud Precision | Fraud Recall | Fraud F1-Score | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 83% | 64% | 0.72 | — |
| Logistic Regression + SMOTE | 6% | 92% | 0.11 | — |
| Random Forest (`0.30` cutoff) | 83% | 85% | 0.84 | 0.863 |
| **XGBoost (`0.30` cutoff)** | **84%** | **85%** | **0.84** | **0.879** |

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
