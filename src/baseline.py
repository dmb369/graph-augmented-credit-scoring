"""
Baseline credit risk models - standard approach found across most public
credit-scoring repos: encode categoricals, train Logistic Regression,
Random Forest, and XGBoost, evaluate with AUC / KS / Gini / F1 on the
bad-risk (minority, default) class.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import xgboost as xgb
import json

RANDOM_STATE = 42

df = pd.read_csv("../data/GermanCredit.csv")
# credit_risk: 1 = good, 0 = bad -> we want to predict BAD (default) risk as positive class
df["target"] = 1 - df["credit_risk"]  # 1 = bad/default, 0 = good
df = df.drop(columns=["credit_risk"])

cat_cols = df.select_dtypes(include="object").columns.tolist()
num_cols = [c for c in df.columns if c not in cat_cols + ["target"]]

print(f"Rows: {len(df)}, Categorical: {len(cat_cols)}, Numeric: {len(num_cols)}")
print(f"Bad-risk rate (positive class prevalence): {df['target'].mean():.3f}")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)

# Ordinal-encode categoricals (fit on train only, to avoid leakage)
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_train_enc = X_train.copy()
X_test_enc = X_test.copy()
X_train_enc[cat_cols] = enc.fit_transform(X_train[cat_cols])
X_test_enc[cat_cols] = enc.transform(X_test[cat_cols])

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_enc)
X_test_scaled = scaler.transform(X_test_enc)

results = {}

def ks_statistic(y_true, y_prob):
    from scipy.stats import ks_2samp
    good = y_prob[y_true == 0]
    bad = y_prob[y_true == 1]
    return ks_2samp(good, bad).statistic

def evaluate(name, y_true, y_prob, y_pred):
    auc = roc_auc_score(y_true, y_prob)
    gini = 2 * auc - 1
    ks = ks_statistic(y_true.values, y_prob)
    f1 = f1_score(y_true, y_pred)
    results[name] = {"AUC": auc, "Gini": gini, "KS": ks, "F1_bad_risk": f1}
    print(f"\n== {name} ==")
    print(f"AUC={auc:.4f}  Gini={gini:.4f}  KS={ks:.4f}  F1(bad-risk)={f1:.4f}")

# 1. Logistic Regression
lr = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
lr.fit(X_train_scaled, y_train)
prob = lr.predict_proba(X_test_scaled)[:, 1]
pred = lr.predict(X_test_scaled)
evaluate("Logistic Regression (baseline)", y_test, prob, pred)

# 2. Random Forest
rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train_enc, y_train)
prob = rf.predict_proba(X_test_enc)[:, 1]
pred = rf.predict(X_test_enc)
evaluate("Random Forest (baseline)", y_test, prob, pred)

# 3. Plain XGBoost (no imbalance handling, no graph features) -- this is the
#    baseline we will try to beat with the novelty pipeline
xgb_base = xgb.XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="auc", random_state=RANDOM_STATE
)
xgb_base.fit(X_train_enc, y_train)
prob = xgb_base.predict_proba(X_test_enc)[:, 1]
pred = xgb_base.predict(X_test_enc)
evaluate("XGBoost (baseline, no imbalance handling)", y_test, prob, pred)

with open("../results/baseline_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved -> baseline_results.json")
