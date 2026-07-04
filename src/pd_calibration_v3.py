"""
PD calibration + rating grades + ECL, built on the FINAL v3 ensemble model
(LogReg + RandomForest + XGBoost-v2 + CatBoost, averaged).

Wraps the 4-model ensemble in a single sklearn-compatible estimator so it
can go through CalibratedClassifierCV like any other classifier.
"""
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score
import xgboost as xgb
from catboost import CatBoostClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
K_NEIGHBORS_GRAPH = 15
BEST_XGB_PARAMS = {'subsample': 0.8, 'n_estimators': 200, 'min_child_weight': 1,
                    'max_depth': 3, 'learning_rate': 0.02, 'colsample_bytree': 0.7}

df = pd.read_csv("../data/GermanCredit.csv")
df["target"] = 1 - df["credit_risk"]
df = df.drop(columns=["credit_risk"])
cat_cols = df.select_dtypes(include="object").columns.tolist()
df["installment_burden"] = df["amount"] / df["duration"]
df["amount_per_dependent"] = df["amount"] / df["people_liable"]
num_cols = [c for c in df.columns if c not in cat_cols + ["target"]]
graph_cols = ["g_wdr", "g_pdr", "g_dist"]

X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)
y_train_arr = y_train.values
spw = (y_train == 0).sum() / (y_train == 1).sum()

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
    weighted = (y_train_arr[idx] * w).sum(axis=1) / w.sum(axis=1)
    plain = y_train_arr[idx].mean(axis=1)
    avg_dist = d.mean(axis=1)
    return np.column_stack([weighted, plain, avg_dist])

train_gf = graph_feats_onehot(X_train, y_train_arr, X_train, True)
test_gf = graph_feats_onehot(X_train, y_train_arr, X_test, False)

X_train_full = pd.concat([X_train.reset_index(drop=True),
                           pd.DataFrame(train_gf, columns=graph_cols)], axis=1)
X_test_full = pd.concat([X_test.reset_index(drop=True),
                          pd.DataFrame(test_gf, columns=graph_cols)], axis=1)
y_train_reset = y_train.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)


class EnsembleCreditRiskModel(ClassifierMixin, BaseEstimator):
    """Sklearn-compatible wrapper averaging LR + RF + XGBoost + CatBoost,
    so the whole ensemble can be calibrated as one unit via CalibratedClassifierCV."""

    def __init__(self, cat_cols=None, num_plus_graph_cols=None, spw=1.0, random_state=42):
        self.cat_cols = cat_cols
        self.num_plus_graph_cols = num_plus_graph_cols
        self.spw = spw
        self.random_state = random_state

    def fit(self, X, y):
        X = pd.DataFrame(X, columns=self.cat_cols + self.num_plus_graph_cols).reset_index(drop=True)
        y = pd.Series(np.asarray(y)).reset_index(drop=True)
        self.classes_ = np.array([0, 1])

        self.enc_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_enc = X.copy()
        X_enc[self.cat_cols] = self.enc_.fit_transform(X[self.cat_cols])
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_enc)

        self.lr_ = LogisticRegression(max_iter=2000, random_state=self.random_state, class_weight="balanced")
        self.rf_ = RandomForestClassifier(n_estimators=300, random_state=self.random_state,
                                           n_jobs=-1, class_weight="balanced")
        self.xgb_ = xgb.XGBClassifier(eval_metric="auc", scale_pos_weight=self.spw,
                                       random_state=self.random_state, **BEST_XGB_PARAMS)
        self.lr_.fit(X_scaled, y)
        self.rf_.fit(X_enc, y)
        self.xgb_.fit(X_enc, y)

        X_cb = X.copy()
        for c in self.cat_cols:
            X_cb[c] = X_cb[c].astype(str)
        self.cat_idx_ = [X_cb.columns.get_loc(c) for c in self.cat_cols]
        self.cb_ = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05,
                                       scale_pos_weight=self.spw, verbose=False,
                                       random_state=self.random_state)
        self.cb_.fit(X_cb, y, cat_features=self.cat_idx_)
        self._X_cb_cols = X_cb.columns.tolist()
        return self

    def predict_proba(self, X):
        X = pd.DataFrame(X, columns=self.cat_cols + self.num_plus_graph_cols).reset_index(drop=True)
        X_enc = X.copy()
        X_enc[self.cat_cols] = self.enc_.transform(X[self.cat_cols])
        X_scaled = self.scaler_.transform(X_enc)
        X_cb = X.copy()
        for c in self.cat_cols:
            X_cb[c] = X_cb[c].astype(str)
        X_cb = X_cb[self._X_cb_cols]

        p = (self.lr_.predict_proba(X_scaled)[:, 1] + self.rf_.predict_proba(X_enc)[:, 1] +
             self.xgb_.predict_proba(X_enc)[:, 1] + self.cb_.predict_proba(X_cb)[:, 1]) / 4.0
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


ordered_cols = cat_cols + num_cols + graph_cols
X_train_arr = X_train_full[ordered_cols]
X_test_arr = X_test_full[ordered_cols]

ensemble = EnsembleCreditRiskModel(cat_cols=cat_cols, num_plus_graph_cols=num_cols + graph_cols,
                                    spw=spw, random_state=RANDOM_STATE)

# raw (uncalibrated) ensemble
ensemble.fit(X_train_arr, y_train_reset)
raw_scores = ensemble.predict_proba(X_test_arr)[:, 1]

# calibrated ensemble (5-fold isotonic)
calibrated = CalibratedClassifierCV(ensemble, method="isotonic", cv=5)
calibrated.fit(X_train_arr, y_train_reset)
pd_calibrated = calibrated.predict_proba(X_test_arr)[:, 1]

brier_raw = brier_score_loss(y_test_reset, raw_scores)
brier_cal = brier_score_loss(y_test_reset, pd_calibrated)
auc = roc_auc_score(y_test_reset, pd_calibrated)
print(f"Brier score - raw ensemble score:  {brier_raw:.4f}")
print(f"Brier score - calibrated PD:       {brier_cal:.4f}  (lower = better-calibrated)")
print(f"AUC:                               {auc:.4f}")

frac_pos_raw, mean_pred_raw = calibration_curve(y_test_reset, raw_scores, n_bins=8, strategy="quantile")
frac_pos_cal, mean_pred_cal = calibration_curve(y_test_reset, pd_calibrated, n_bins=8, strategy="quantile")

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
ax.plot(mean_pred_raw, frac_pos_raw, "o-", color="#94a3b8", label="Raw ensemble score")
ax.plot(mean_pred_cal, frac_pos_cal, "o-", color="#7c3aed", label="Calibrated PD (isotonic)")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed default rate")
ax.set_title("v3 ensemble: raw score vs. true Probability of Default")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("../results/pd_calibration_v3.png", dpi=150)

test_results = pd.DataFrame({"PD": pd_calibrated, "default": y_test_reset.values})
test_results["rating_grade"] = pd.qcut(test_results["PD"], q=10, labels=[f"Grade {i}" for i in range(1, 11)])

grade_summary = test_results.groupby("rating_grade", observed=True).agg(
    n_borrowers=("PD", "size"),
    avg_PD=("PD", "mean"),
    observed_default_rate=("default", "mean"),
).reset_index()

LGD_ASSUMPTION = 0.45
ead_by_grade = X_test_full["amount"].groupby(test_results["rating_grade"].values, observed=True).mean()
grade_summary["EAD_avg"] = grade_summary["rating_grade"].astype(str).map(
    {str(k): v for k, v in ead_by_grade.items()}
).astype(float)
grade_summary["ECL_per_borrower"] = grade_summary["avg_PD"] * LGD_ASSUMPTION * grade_summary["EAD_avg"]

print("\nRating-grade breakdown with Expected Credit Loss (ECL = PD x LGD x EAD):")
print(grade_summary.round(3).to_string(index=False))

grade_summary.to_csv("../results/pd_rating_grades_v3.csv", index=False)
print("\nSaved -> pd_calibration_v3.png, pd_rating_grades_v3.csv")
