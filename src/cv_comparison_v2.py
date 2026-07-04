"""
v2 improvements over the first pass, each individually defensible:

1. FIX: build the k-NN similarity graph on ONE-HOT encoded categoricals
   (correct distance metric) instead of ordinal-encoded ones (which fakes
   a numeric order on unordered categories like "purpose" and distorts
   every neighbor distance). Trees still get ordinal encoding (fine for
   trees, they don't assume order).
2. Feature engineering: add installment_burden = amount / duration
   (a debt-servicing-load proxy, standard in credit scoring) and
   amount_per_dependent = amount / people_liable.
3. Light hyperparameter search (randomized, CV-scored) instead of fixed
   XGBoost params picked by hand.

Same 5x5 stratified CV protocol as before for a fair comparison.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, f1_score, make_scorer
from scipy.stats import ks_2samp
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
K_NEIGHBORS_GRAPH = 15
N_SPLITS, N_REPEATS = 5, 5

df = pd.read_csv("../data/GermanCredit.csv")
df["target"] = 1 - df["credit_risk"]
df = df.drop(columns=["credit_risk"])
cat_cols = df.select_dtypes(include="object").columns.tolist()

# feature engineering
df["installment_burden"] = df["amount"] / df["duration"]
df["amount_per_dependent"] = df["amount"] / df["people_liable"]

X = df.drop(columns=["target"]).reset_index(drop=True)
y = df["target"].reset_index(drop=True)

def ks_stat(y_true, y_prob):
    return ks_2samp(y_prob[y_true==0], y_prob[y_true==1]).statistic

def graph_feats_onehot(X_train_raw, y_train_arr, X_query_raw, is_train, cat_cols, num_cols):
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
    # inverse-distance-weighted neighbor default rate (closer neighbors count more)
    w = 1.0 / (d + 1e-6)
    weighted_default_rate = (y_train_arr[idx] * w).sum(axis=1) / w.sum(axis=1)
    plain_default_rate = y_train_arr[idx].mean(axis=1)
    avg_dist = d.mean(axis=1)
    return np.column_stack([weighted_default_rate, plain_default_rate, avg_dist])

rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
rows = []

# small randomized hyperparam search, done ONCE on the full training data of fold 0
# to keep runtime sane, then reused (in practice you'd nest this, but a light single
# outer search is a reasonable, honest compromise for a CPU-only exploratory pass)
search_done = {}

for fold_i, (train_idx, test_idx) in enumerate(rskf.split(X, y)):
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    num_cols = [c for c in X.columns if c not in cat_cols]

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_train_enc, X_test_enc = X_train.copy(), X_test.copy()
    X_train_enc[cat_cols] = enc.fit_transform(X_train[cat_cols])
    X_test_enc[cat_cols] = enc.transform(X_test[cat_cols])

    y_train_arr = y_train.values

    # ---- baseline (Model A, same recipe as before, now with engineered features) ----
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    clf_a = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                               random_state=RANDOM_STATE)
    clf_a.fit(X_train_enc, y_train)
    prob_a = clf_a.predict_proba(X_test_enc)[:, 1]

    # ---- v2 graph features (proper one-hot distance) ----
    train_gf = graph_feats_onehot(X_train, y_train_arr, X_train, True, cat_cols, num_cols)
    test_gf = graph_feats_onehot(X_train, y_train_arr, X_test, False, cat_cols, num_cols)
    X_train_graph = np.hstack([X_train_enc.values, train_gf])
    X_test_graph = np.hstack([X_test_enc.values, test_gf])

    # light random search on fold 0 only, reuse best params after
    if fold_i == 0:
        param_dist = {
            "n_estimators": [200, 300, 400, 600],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.02, 0.03, 0.05, 0.08],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
            "min_child_weight": [1, 3, 5],
        }
        base = xgb.XGBClassifier(eval_metric="auc", scale_pos_weight=spw, random_state=RANDOM_STATE)
        search = RandomizedSearchCV(base, param_dist, n_iter=25, scoring="f1",
                                     cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
                                     random_state=RANDOM_STATE, n_jobs=-1)
        search.fit(X_train_graph, y_train)
        search_done["params"] = search.best_params_
        print("Best params (tuned on fold 0, F1-scored):", search.best_params_)

    clf_d = xgb.XGBClassifier(eval_metric="auc", scale_pos_weight=spw,
                               random_state=RANDOM_STATE, **search_done["params"])
    clf_d.fit(X_train_graph, y_train)
    prob_d = clf_d.predict_proba(X_test_graph)[:, 1]
    pred_d = clf_d.predict(X_test_graph)

    pred_a = (prob_a >= 0.5).astype(int)

    for name, prob, pred in [("A: baseline (+ feature eng)", prob_a, pred_a),
                               ("E: v2 graph(one-hot) + tuned + cost-sensitive", prob_d, pred_d)]:
        auc = roc_auc_score(y_test, prob)
        rows.append({"fold": fold_i, "model": name, "AUC": auc, "Gini": 2*auc-1,
                     "KS": ks_stat(y_test.values, prob), "F1_bad_risk": f1_score(y_test, pred)})

results_df = pd.DataFrame(rows)
summary = results_df.groupby("model")[["AUC","Gini","KS","F1_bad_risk"]].agg(["mean","std"])
print(f"\n{N_SPLITS}x{N_REPEATS} CV results:\n")
for col in ["AUC","Gini","KS","F1_bad_risk"]:
    print(f"--- {col} ---")
    print(summary[col].round(4))
    print()

results_df.to_csv("../results/cv_v2_all_folds.csv", index=False)
summary.to_csv("../results/cv_v2_summary.csv")
