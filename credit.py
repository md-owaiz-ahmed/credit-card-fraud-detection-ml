import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

df = pd.read_csv("Creditcard.csv/creditcard.csv")
print("Data Shape :", df.shape)
print("\n Missing values :\n", df.isnull().sum().max())
print(df.head())
print("\n Class Count:\n", df["Class"].value_counts())
print("\n Class percentage:\n", df["Class"].value_counts(normalize =True)*100)
print("\nFirst 5 rows:")
print(df[['Time', 'V1', 'V2', 'Amount', 'Class']].head())
print(df.describe()[["Time", "Amount"]])

X = df.drop(columns = "Class")
Y = df["Class"]
print(X.shape)
print(Y.shape)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size = 0.2,
    random_state = 42,
    stratify = Y)

print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)
print("Y_train Shape:", Y_train.shape)
print("Y_test Shape:", Y_test.shape)


scaler = RobustScaler()

# Fit ONLY on training data, then transform both train and test
X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

print("Y_train value count:", Y_train.value_counts())
print("Y_test value count:", Y_test.value_counts())

model = LogisticRegression(max_iter = 1000)
model.fit(X_train, Y_train)
predictions = model.predict(X_test)
print(predictions)

print("Accuracy :", accuracy_score(Y_test, predictions))
print("Confusion Matrix:", confusion_matrix(Y_test, predictions))
print("Classification Report:", classification_report(Y_test, predictions))

smote = SMOTE(random_state = 42)
X_train_smote, Y_train_smote = smote.fit_resample(X_train, Y_train)
print("Y_train_smote :", Y_train_smote.value_counts())

smote_model = LogisticRegression(max_iter = 1000)
smote_model.fit(X_train_smote, Y_train_smote)
smote_predictions = smote_model.predict(X_test)
print(smote_predictions)

print("Accuracy :", accuracy_score(Y_test, smote_predictions))
print("Confusion Matrix:", confusion_matrix(Y_test, smote_predictions))
print("Classification Report:", classification_report(Y_test, smote_predictions))



#Random Forest
rf_model = RandomForestClassifier(class_weight = "balanced",
                    random_state = 42, n_jobs = -1 )
rf_model.fit(X_train, Y_train)
rf_predictions = rf_model.predict(X_test)
print(rf_predictions)

print("Accuracy :", accuracy_score(Y_test, rf_predictions))
print("Confusion Matrix:", confusion_matrix(Y_test, rf_predictions))
print("Classification Report:", classification_report(Y_test, rf_predictions))


# Get the probability that each transaction is Fraud (column index 1)
y_probs = rf_model.predict_proba(X_test)[:, 1]

# Apply a custom cutoff of 0.30 instead of the default 0.50
custom_predictions = (y_probs >= 0.30).astype(int)

print("Accuracy :", accuracy_score(Y_test, custom_predictions))
print("Confusion Matrix:", confusion_matrix(Y_test, custom_predictions))
print("Classification Report:", classification_report(Y_test, custom_predictions))

# Calculate the single PR-AUC score using probabilities
pr_auc = average_precision_score(Y_test, y_probs)
print("PR-AUC Score:", pr_auc)

# Plot Precision vs. Recall across all thresholds
precision, recall, thresholds = precision_recall_curve(Y_test, y_probs)
plt.plot(recall, precision)
plt.xlabel("Recall (Frauds Caught)")
plt.ylabel("Precision (Accuracy of Fraud Alerts)")
plt.title(f"Precision-Recall Curve (PR-AUC = {pr_auc:.3f})")
plt.show()

#XGBClassifier
# Calculate imbalance ratio from Y_train
ratio = (Y_train == 0).sum() / (Y_train == 1).sum()

xgb_model = XGBClassifier(
    scale_pos_weight = ratio,
    random_state = 42,
    eval_metric = "logloss"
)
xgb_model.fit(X_train, Y_train)
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
print("XGBoost PR-AUC Score :", average_precision_score(Y_test, xgb_probs))

xgb_predictions = (xgb_probs >= 0.30).astype(int)
print("Confusion Matrix:", confusion_matrix(Y_test, xgb_predictions))
print("Classification Matrix:", classification_report(Y_test, xgb_predictions ))

# Save the winning XGBoost model
xgb_model.save_model("fraud_xgb_model.json")
print("Model saved successfully!")

# Quick check: load it back and verify the score matches
loaded_model = XGBClassifier()
loaded_model.load_model("fraud_xgb_model.json")
reloaded_probs = loaded_model.predict_proba(X_test)[:, 1]
print("Reloaded Model PR-AUC:", average_precision_score(Y_test, reloaded_probs))


import joblib

# 1. Save the fitted RobustScaler
joblib.dump(scaler, "robust_scaler.pkl")

# 2. Save 5 unscaled normal + 5 unscaled fraud test rows for the Streamlit demo
raw_test = df.loc[X_test.index]
sample_normal = raw_test[raw_test["Class"] == 0].head(5)
sample_fraud = raw_test[raw_test["Class"] == 1].head(5)
sample_df = pd.concat([sample_normal, sample_fraud])
sample_df.to_csv("sample_transactions.csv", index=False)

print("Scaler and sample_transactions.csv saved successfully!")

