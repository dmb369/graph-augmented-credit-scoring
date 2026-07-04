"""
PD calibration + rating grades + ECL, now built on the v2 novelty model:
  - one-hot-distance graph features (bug fix from v1)
  - inverse-distance-weighted neighbor default rate
  - engineered features (installment_burden, amount_per_dependent)
  - tuned XGBoost hyperparams (from the randomized search in cv_comparison_v2.py)
  - cost-sensitive weighting
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_STATE = 42
K_NEIGHBORS_GRAPH = 15
# best params found in cv_comparison_v2.py's randomized search (F1-scored, 3-fold)
BEST_PARAMS = {'subsample': 0.8, 'n_estimators': 200, 'min_child_weight': 1,
               'max_depth': 3, 'learning_rate': 0.02, 'colsample_bytree': 0.7}

df = pd.read_csv("../data/GermanCredit.csv")
df["target"] = 1 - df["credit_risk"]
df = df.drop(columns=["credit_risk"])
cat_cols = df.select_dtypes(include="object").columns.tolist()

# feature engineering (same as v2)
df["installment_burden"] = df["amount"] / df["duration"]
df["amount_per_dependent"] = df["amount"] / df["people_liable"]
num_cols = [c for c in df.columns if c not in cat_cols + ["target"]]

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_train_enc, X_test_enc = X_train.copy(), X_test.copy()
X_train_enc[cat_cols] = enc.fit_transform(X_train[cat_cols])
X_test_enc[cat_cols] = enc.transform(X_test[cat_cols])
y_train_arr = y_train.values

# ---- v2 graph features: one-hot distance + inverse-distance weighting ----
def graph_feats_onehot(X_train_raw, y_train_arr, X_query_raw, is_train):
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_cat = ohe.fit_transform(X_train_raw[cat_cols])
    query_cat = ohe.transform(X_query_raw[cat_cols])
    sc = StandardScaler()
    train_num = sc.fit_transform(X_train_raw[num_cols])
    query_num = sc.transform(X_query_raw[num_cols])
    train_full = np.hstack([train_cat, train_num])
    query_full = np.hstack([query_cat, query_num])

    nn = NearestNeighbors(n_neighbors=K_NEIGHBORS_GRAPH + 1).fit(train_full)
    d, idx = nn.kneighbors(query_full)
    if is_train:
        d, idx = d[:, 1:], idx[:, 1:]
    else:
        d, idx = d[:, :K_NEIGHBORS_GRAPH], idx[:, :K_NEIGHBORS_GRAPH]
    w = 1.0 / (d + 1e-6)
    weighted_default_rate = (y_train_arr[idx] * w).sum(axis=1) / w.sum(axis=1)
    plain_default_rate = y_train_arr[idx].mean(axis=1)
    avg_dist = d.mean(axis=1)
    return np.column_stack([weighted_default_rate, plain_default_rate, avg_dist])

train_gf = graph_feats_onehot(X_train, y_train_arr, X_train, True)
test_gf = graph_feats_onehot(X_train, y_train_arr, X_test, False)
X_train_final = np.hstack([X_train_enc.values, train_gf])
X_test_final = np.hstack([X_test_enc.values, test_gf])

spw = (y_train == 0).sum() / (y_train == 1).sum()
base_clf = xgb.XGBClassifier(eval_metric="auc", scale_pos_weight=spw,
                              random_state=RANDOM_STATE, **BEST_PARAMS)

# ---- calibrate raw scores into true PDs (5-fold isotonic on train) ----
calibrated_clf = CalibratedClassifierCV(base_clf, method="isotonic", cv=5)
calibrated_clf.fit(X_train_final, y_train)

raw_clf = xgb.XGBClassifier(eval_metric="auc", scale_pos_weight=spw,
                             random_state=RANDOM_STATE, **BEST_PARAMS)
raw_clf.fit(X_train_final, y_train)
raw_scores = raw_clf.predict_proba(X_test_final)[:, 1]
pd_calibrated = calibrated_clf.predict_proba(X_test_final)[:, 1]

brier_raw = brier_score_loss(y_test, raw_scores)
brier_cal = brier_score_loss(y_test, pd_calibrated)
auc = roc_auc_score(y_test, pd_calibrated)
print(f"Brier score - raw v2 score:      {brier_raw:.4f}")
print(f"Brier score - calibrated PD:     {brier_cal:.4f}  (lower = better-calibrated)")
print(f"AUC:                             {auc:.4f}")

frac_pos_raw, mean_pred_raw = calibration_curve(y_test, raw_scores, n_bins=8, strategy="quantile")
frac_pos_cal, mean_pred_cal = calibration_curve(y_test, pd_calibrated, n_bins=8, strategy="quantile")

fig, ax = plt.subplots(figsize=(6,6))
ax.plot([0,1],[0,1], "k--", label="Perfectly calibrated")
ax.plot(mean_pred_raw, frac_pos_raw, "o-", color="#94a3b8", label="Raw v2 score")
ax.plot(mean_pred_cal, frac_pos_cal, "o-", color="#16a34a", label="Calibrated PD (isotonic)")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed default rate")
ax.set_title("v2 model: raw score vs. true Probability of Default")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("../results/pd_calibration_v2.png", dpi=150)

# ---- rating grades + ECL ----
test_results = pd.DataFrame({"PD": pd_calibrated, "default": y_test.values})
test_results["rating_grade"] = pd.qcut(test_results["PD"], q=10, labels=[f"Grade {i}" for i in range(1,11)])

grade_summary = test_results.groupby("rating_grade", observed=True).agg(
    n_borrowers=("PD","size"),
    avg_PD=("PD","mean"),
    observed_default_rate=("default","mean"),
).reset_index()

LGD_ASSUMPTION = 0.45
grade_summary["EAD_avg"] = df.loc[X_test.index, "amount"].groupby(
    test_results["rating_grade"].values, observed=True
).mean().values
grade_summary["ECL_per_borrower"] = grade_summary["avg_PD"] * LGD_ASSUMPTION * grade_summary["EAD_avg"]

print("\nRating-grade breakdown with Expected Credit Loss (ECL = PD x LGD x EAD):")
print(grade_summary.round(3).to_string(index=False))

grade_summary.to_csv("../results/pd_rating_grades_v2.csv", index=False)
print("\nSaved -> pd_calibration_v2.png, pd_rating_grades_v2.csv")
