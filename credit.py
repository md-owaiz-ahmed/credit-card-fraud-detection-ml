import joblib
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

# ==============================================================================
# 1. DATA LOADING & EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
df = pd.read_csv("Creditcard.csv/creditcard.csv")

print("Data Shape :", df.shape)
print("\n Missing values :\n", df.isnull().sum().max())  # Verify there are no null entries
print(df.head())

# Check class distribution (highlights extreme imbalance: ~99.83% Normal vs ~0.17% Fraud)
print("\n Class Count:\n", df["Class"].value_counts())
print("\n Class percentage:\n", df["Class"].value_counts(normalize=True) * 100)

print("\nFirst 5 rows:")
print(df[["Time", "V1", "V2", "Amount", "Class"]].head())

# Inspect scale and outliers in Time and Amount (V1-V28 are already PCA-transformed)
print(df.describe()[["Time", "Amount"]])


# ==============================================================================
# 2. FEATURE-TARGET SPLIT & STRATIFIED TRAIN-TEST SPLIT
# ==============================================================================
X = df.drop(columns="Class")  # 30 input features (Time, V1-V28, Amount)
Y = df["Class"]               # Target variable (0 = Normal, 1 = Fraud)
print(X.shape)
print(Y.shape)

# Use stratify=Y so both train and test sets preserve the exact same 0.17% fraud ratio
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)
print("Y_train Shape:", Y_train.shape)
print("Y_test Shape:", Y_test.shape)


# ==============================================================================
# 3. FEATURE SCALING (PREVENTING DATA LEAKAGE)
# ==============================================================================
# RobustScaler uses median and IQR, making it resistant to extreme transaction outliers
scaler = RobustScaler()

# Fit ONLY on training data to prevent data leakage, then transform both sets
X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

print("Y_train value count:", Y_train.value_counts())
print("Y_test value count:", Y_test.value_counts())


# ==============================================================================
# 4. MODEL 1: BASELINE LOGISTIC REGRESSION (NO IMBALANCE HANDLING)
# ==============================================================================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)
predictions = model.predict(X_test)
print(predictions)

# Note: High accuracy (~99.9%) is misleading here due to extreme class imbalance;
# focus on Fraud (Class 1) Precision, Recall, and F1-score instead.
print("Accuracy :", accuracy_score(Y_test, predictions))
print("Confusion Matrix:", confusion_matrix(Y_test, predictions))
print("Classification Report:", classification_report(Y_test, predictions))


# ==============================================================================
# 5. MODEL 2: LOGISTIC REGRESSION WITH SMOTE OVERSAMPLING
# ==============================================================================
# Apply SMOTE strictly on X_train (never X_test) to synthesize minority fraud samples
smote = SMOTE(random_state=42)
X_train_smote, Y_train_smote = smote.fit_resample(X_train, Y_train)
print("Y_train_smote :", Y_train_smote.value_counts())

smote_model = LogisticRegression(max_iter=1000)
smote_model.fit(X_train_smote, Y_train_smote)
smote_predictions = smote_model.predict(X_test)
print(smote_predictions)

# SMOTE boosts Recall (catches more fraud) but sharply drops Precision (many false alarms)
print("Accuracy :", accuracy_score(Y_test, smote_predictions))
print("Confusion Matrix:", confusion_matrix(Y_test, smote_predictions))
print("Classification Report:", classification_report(Y_test, smote_predictions))


# ==============================================================================
# 6. MODEL 3: BALANCED RANDOM FOREST & THRESHOLD TUNING
# ==============================================================================
# class_weight="balanced" penalizes misclassifying minority fraud cases more heavily
rf_model = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
rf_model.fit(X_train, Y_train)
rf_predictions = rf_model.predict(X_test)
print(rf_predictions)

print("Accuracy :", accuracy_score(Y_test, rf_predictions))
print("Confusion Matrix:", confusion_matrix(Y_test, rf_predictions))
print("Classification Report:", classification_report(Y_test, rf_predictions))

# Predict fraud probabilities (column 1) to tune the decision threshold
y_probs = rf_model.predict_proba(X_test)[:, 1]

# Lower cutoff from default 0.50 to 0.30 to catch more fraud while keeping precision high
custom_predictions = (y_probs >= 0.30).astype(int)

print("Accuracy :", accuracy_score(Y_test, custom_predictions))
print("Confusion Matrix:", confusion_matrix(Y_test, custom_predictions))
print("Classification Report:", classification_report(Y_test, custom_predictions))

# PR-AUC (Average Precision) is the gold-standard metric for imbalanced datasets
pr_auc = average_precision_score(Y_test, y_probs)
print("PR-AUC Score:", pr_auc)

# Visualize the Precision-Recall tradeoff across all probability thresholds
precision, recall, thresholds = precision_recall_curve(Y_test, y_probs)
plt.plot(recall, precision)
plt.xlabel("Recall (Frauds Caught)")
plt.ylabel("Precision (Accuracy of Fraud Alerts)")
plt.title(f"Precision-Recall Curve (PR-AUC = {pr_auc:.3f})")
plt.show()


# ==============================================================================
# 7. MODEL 4: COST-SENSITIVE XGBOOST (FINAL WINNING MODEL)
# ==============================================================================
# Compute negative-to-positive ratio (~577) so XGBoost weights fraud errors proportionally
ratio = (Y_train == 0).sum() / (Y_train == 1).sum()

xgb_model = XGBClassifier(
    scale_pos_weight=ratio,
    random_state=42,
    eval_metric="logloss",
)
xgb_model.fit(X_train, Y_train)

# Evaluate using PR-AUC and the tuned 0.30 probability cutoff
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
print("XGBoost PR-AUC Score :", average_precision_score(Y_test, xgb_probs))

xgb_predictions = (xgb_probs >= 0.30).astype(int)
print("Confusion Matrix:", confusion_matrix(Y_test, xgb_predictions))
print("Classification Matrix:", classification_report(Y_test, xgb_predictions))


# ==============================================================================
# 8. EXPORT ARTIFACTS FOR STREAMLIT DEPLOYMENT
# ==============================================================================
# Save the trained XGBoost model in JSON format
xgb_model.save_model("fraud_xgb_model.json")
print("Model saved successfully!")

# Sanity check: reload the saved model and confirm predictions match
loaded_model = XGBClassifier()
loaded_model.load_model("fraud_xgb_model.json")
reloaded_probs = loaded_model.predict_proba(X_test)[:, 1]
print("Reloaded Model PR-AUC:", average_precision_score(Y_test, reloaded_probs))

# Save the fitted RobustScaler so the Streamlit app scales inputs identically
joblib.dump(scaler, "robust_scaler.pkl")

# Export 5 normal + 5 fraud rows from the untouched test set for the Streamlit demo
raw_test = df.loc[X_test.index]
sample_normal = raw_test[raw_test["Class"] == 0].head(5)
sample_fraud = raw_test[raw_test["Class"] == 1].head(5)
sample_df = pd.concat([sample_normal, sample_fraud])
sample_df.to_csv("sample_transactions.csv", index=False)

print("Scaler and sample_transactions.csv saved successfully!")