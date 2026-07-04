"""
Turn the model's raw score into an actual Probability of Default (PD),
the way a real credit risk team would:
  1. Calibrate raw XGBoost scores into true probabilities (isotonic regression)
  2. Check calibration quality (reliability diagram + Brier score)
  3. Bucket borrowers into rating grades (like AAA..CCC / 1..10 master scale)
  4. Compute Expected Credit Loss (ECL = PD x LGD x EAD) per grade, IFRS 9 style
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_STATE = 42
K_NEIGHBORS_GRAPH = 15

df = pd.read_csv("../data/GermanCredit.csv")
df["target"] = 1 - df["credit_risk"]
df = df.drop(columns=["credit_risk"])
cat_cols = df.select_dtypes(include="object").columns.tolist()

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_train_enc, X_test_enc = X_train.copy(), X_test.copy()
X_train_enc[cat_cols] = enc.fit_transform(X_train[cat_cols])
X_test_enc[cat_cols] = enc.transform(X_test[cat_cols])

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_enc)
X_test_scaled = scaler.transform(X_test_enc)
y_train_arr = y_train.values

# graph features (Model D recipe)
nn_model = NearestNeighbors(n_neighbors=K_NEIGHBORS_GRAPH + 1).fit(X_train_scaled)

def graph_feats(query, is_train):
    d, idx = nn_model.kneighbors(query)
    if is_train:
        d, idx = d[:, 1:], idx[:, 1:]
    else:
        d, idx = d[:, :K_NEIGHBORS_GRAPH], idx[:, :K_NEIGHBORS_GRAPH]
    return np.column_stack([y_train_arr[idx].mean(axis=1), d.mean(axis=1)])

X_train_final = np.hstack([X_train_enc.values, graph_feats(X_train_scaled, True)])
X_test_final = np.hstack([X_test_enc.values, graph_feats(X_test_scaled, False)])

spw = (y_train == 0).sum() / (y_train == 1).sum()
base_clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                              scale_pos_weight=spw, random_state=RANDOM_STATE)

# ---- Step 1: calibrate raw scores into true PDs (5-fold isotonic on train) ----
calibrated_clf = CalibratedClassifierCV(base_clf, method="isotonic", cv=5)
calibrated_clf.fit(X_train_final, y_train)

raw_clf = base_clf.fit(X_train_final, y_train)  # uncalibrated, for comparison
raw_scores = raw_clf.predict_proba(X_test_final)[:, 1]
pd_calibrated = calibrated_clf.predict_proba(X_test_final)[:, 1]

# ---- Step 2: calibration quality ----
brier_raw = brier_score_loss(y_test, raw_scores)
brier_cal = brier_score_loss(y_test, pd_calibrated)
print(f"Brier score - raw XGBoost score:  {brier_raw:.4f}")
print(f"Brier score - calibrated PD:      {brier_cal:.4f}  (lower = better-calibrated probabilities)")
print(f"AUC (unaffected by calibration):  {roc_auc_score(y_test, pd_calibrated):.4f}")

frac_pos_raw, mean_pred_raw = calibration_curve(y_test, raw_scores, n_bins=8, strategy="quantile")
frac_pos_cal, mean_pred_cal = calibration_curve(y_test, pd_calibrated, n_bins=8, strategy="quantile")

fig, ax = plt.subplots(figsize=(6,6))
ax.plot([0,1],[0,1], "k--", label="Perfectly calibrated")
ax.plot(mean_pred_raw, frac_pos_raw, "o-", color="#94a3b8", label="Raw XGBoost score")
ax.plot(mean_pred_cal, frac_pos_cal, "o-", color="#2563eb", label="Calibrated PD (isotonic)")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed default rate")
ax.set_title("Calibration: raw score vs. true Probability of Default")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("../results/pd_calibration.png", dpi=150)

# ---- Step 3: bucket into rating grades (10-grade master scale, like a bank's) ----
test_results = pd.DataFrame({"PD": pd_calibrated, "default": y_test.values})
test_results["rating_grade"] = pd.qcut(test_results["PD"], q=10, labels=[f"Grade {i}" for i in range(1,11)])

grade_summary = test_results.groupby("rating_grade", observed=True).agg(
    n_borrowers=("PD","size"),
    avg_PD=("PD","mean"),
    observed_default_rate=("default","mean"),
).reset_index()

# ---- Step 4: Expected Credit Loss (IFRS 9 style: ECL = PD x LGD x EAD) ----
# LGD and EAD are placeholder industry-typical assumptions (not in this dataset) -
# in production these would be separate models. EAD proxied by scaled `amount`.
LGD_ASSUMPTION = 0.45   # typical unsecured consumer credit LGD
grade_summary["EAD_avg"] = df.loc[X_test.index, "amount"].groupby(
    test_results["rating_grade"].values, observed=True
).mean().values
grade_summary["ECL_per_borrower"] = grade_summary["avg_PD"] * LGD_ASSUMPTION * grade_summary["EAD_avg"]

print("\nRating-grade breakdown with Expected Credit Loss (ECL = PD x LGD x EAD):")
print(grade_summary.round(3).to_string(index=False))

grade_summary.to_csv("../results/pd_rating_grades.csv", index=False)
print("\nSaved -> pd_calibration.png, pd_rating_grades.csv")
