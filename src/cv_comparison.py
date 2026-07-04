"""
Rigorous comparison using 5-fold stratified cross-validation (repeated 5x
= 25 runs total) so the AUC/KS/Gini/F1 deltas are not just noise from one
lucky/unlucky train-test split (n=1000 is small, so single-split metrics
swing a lot).

Models compared, all on identical folds:
  A. XGBoost, raw features only                          <- baseline
  B. XGBoost, raw + graph-neighbor features               <- graph signal alone
  C. XGBoost, raw + graph-neighbor features + SMOTE        <- + imbalance handling
  D. XGBoost, raw + graph-neighbor features + scale_pos_weight (cost-sensitive,
     cheaper alternative to SMOTE)
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
from scipy.stats import ks_2samp
import xgboost as xgb
import json
import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
K_NEIGHBORS_GRAPH = 15
N_SPLITS = 5
N_REPEATS = 5

df = pd.read_csv("../data/GermanCredit.csv")
df["target"] = 1 - df["credit_risk"]
df = df.drop(columns=["credit_risk"])
cat_cols = df.select_dtypes(include="object").columns.tolist()

X = df.drop(columns=["target"]).reset_index(drop=True)
y = df["target"].reset_index(drop=True)

def ks_stat(y_true, y_prob):
    good = y_prob[y_true == 0]
    bad = y_prob[y_true == 1]
    return ks_2samp(good, bad).statistic

def make_graph_features(X_train_scaled, y_train_arr, X_query_scaled, is_train):
    nn_model = NearestNeighbors(n_neighbors=K_NEIGHBORS_GRAPH + 1, metric="euclidean")
    nn_model.fit(X_train_scaled)
    distances, indices = nn_model.kneighbors(X_query_scaled)
    if is_train:
        distances, indices = distances[:, 1:], indices[:, 1:]
    else:
        distances, indices = distances[:, :K_NEIGHBORS_GRAPH], indices[:, :K_NEIGHBORS_GRAPH]
    neighbor_default_rate = y_train_arr[indices].mean(axis=1)
    neighbor_avg_dist = distances.mean(axis=1)
    return np.column_stack([neighbor_default_rate, neighbor_avg_dist])

rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)

rows = []
for fold_i, (train_idx, test_idx) in enumerate(rskf.split(X, y)):
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_train_enc = X_train.copy()
    X_test_enc = X_test.copy()
    X_train_enc[cat_cols] = enc.fit_transform(X_train[cat_cols])
    X_test_enc[cat_cols] = enc.transform(X_test[cat_cols])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    y_train_arr = y_train.values

    # ---- Model A: baseline, raw features only ----
    clf_a = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                               random_state=RANDOM_STATE)
    clf_a.fit(X_train_enc, y_train)
    prob_a = clf_a.predict_proba(X_test_enc)[:, 1]
    pred_a = clf_a.predict(X_test_enc)

    # ---- graph features (shared by B, C, D) ----
    train_gf = make_graph_features(X_train_scaled, y_train_arr, X_train_scaled, is_train=True)
    test_gf = make_graph_features(X_train_scaled, y_train_arr, X_test_scaled, is_train=False)
    X_train_graph = np.hstack([X_train_enc.values, train_gf])
    X_test_graph = np.hstack([X_test_enc.values, test_gf])

    # ---- Model B: raw + graph features, no imbalance handling ----
    clf_b = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                               random_state=RANDOM_STATE)
    clf_b.fit(X_train_graph, y_train)
    prob_b = clf_b.predict_proba(X_test_graph)[:, 1]
    pred_b = clf_b.predict(X_test_graph)

    # ---- Model C: raw + graph features + SMOTE ----
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train_graph, y_train)
    clf_c = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                               random_state=RANDOM_STATE)
    clf_c.fit(X_res, y_res)
    prob_c = clf_c.predict_proba(X_test_graph)[:, 1]
    pred_c = clf_c.predict(X_test_graph)

    # ---- Model D: raw + graph features + cost-sensitive weighting ----
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    clf_d = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                               scale_pos_weight=spw, random_state=RANDOM_STATE)
    clf_d.fit(X_train_graph, y_train)
    prob_d = clf_d.predict_proba(X_test_graph)[:, 1]
    pred_d = clf_d.predict(X_test_graph)

    for name, prob, pred in [
        ("A: baseline (raw only)", prob_a, pred_a),
        ("B: raw + graph feats", prob_b, pred_b),
        ("C: raw + graph feats + SMOTE", prob_c, pred_c),
        ("D: raw + graph feats + cost-sensitive", prob_d, pred_d),
    ]:
        auc = roc_auc_score(y_test, prob)
        rows.append({
            "fold": fold_i, "model": name,
            "AUC": auc, "Gini": 2 * auc - 1,
            "KS": ks_stat(y_test.values, prob),
            "F1_bad_risk": f1_score(y_test, pred),
        })

results_df = pd.DataFrame(rows)
summary = results_df.groupby("model")[["AUC", "Gini", "KS", "F1_bad_risk"]].agg(["mean", "std"])
pd.set_option("display.width", 140)
print(f"\n{N_SPLITS}-fold x {N_REPEATS}-repeat stratified CV ({N_SPLITS*N_REPEATS} runs per model)\n")
print(summary.round(4))

summary.to_csv("../results/cv_summary.csv")
results_df.to_csv("../results/cv_all_folds.csv", index=False)
print("\nSaved -> cv_summary.csv, cv_all_folds.csv")
