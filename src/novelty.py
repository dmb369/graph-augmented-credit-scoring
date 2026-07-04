"""
NOVELTY PIPELINE
================
Core idea (grounded in the GNN-for-credit-risk literature — e.g. AWS Labs'
GraphSAGE credit scoring paper, and "Temporal-Aware GNN for Credit Risk
Prediction" (Wang et al., 2021) — which show that a borrower's *neighbors*
in a similarity/relationship graph carry predictive signal beyond their own
raw features):

  1. Build a k-NN similarity graph over borrowers in feature space (a cheap,
     CPU-only stand-in for the borrower graph a full GNN would learn on).
  2. Run ONE hop of manual "message passing": for every borrower, aggregate
     the default rate and feature averages of their k nearest neighbors.
     This injects relational/graph information into a plain gradient-boosted
     tree model WITHOUT the cost/complexity of training a real GNN --
     relevant since the target compute budget is a free Colab GPU/CPU.
  3. Combine this with SMOTE oversampling to address the ~30% bad-risk class
     imbalance (inspired by the cGAN-for-imbalance line of work cited in the
     hybrid-GNN credit risk papers, using the lighter-weight SMOTE proxy).
  4. Train XGBoost on [raw features + graph features] with the resampled
     training set and compare against the plain baseline.

No information from the test set touches the KNN graph or SMOTE step --
neighbors for train rows are computed leave-one-out; neighbors for test rows
are computed strictly against the train set.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import json

RANDOM_STATE = 42
K_NEIGHBORS_GRAPH = 15  # size of the similarity-graph neighborhood

df = pd.read_csv("../data/GermanCredit.csv")
df["target"] = 1 - df["credit_risk"]
df = df.drop(columns=["credit_risk"])

cat_cols = df.select_dtypes(include="object").columns.tolist()
num_cols = [c for c in df.columns if c not in cat_cols + ["target"]]

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_train_enc = X_train.copy()
X_test_enc = X_test.copy()
X_train_enc[cat_cols] = enc.fit_transform(X_train[cat_cols])
X_test_enc[cat_cols] = enc.transform(X_test[cat_cols])

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train_enc), columns=X_train_enc.columns, index=X_train_enc.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test_enc), columns=X_test_enc.columns, index=X_test_enc.index
)

y_train_arr = y_train.values

# ---------------------------------------------------------------
# Step 1-2: build the k-NN "borrower graph" and do one aggregation hop
# ---------------------------------------------------------------
nn_model = NearestNeighbors(n_neighbors=K_NEIGHBORS_GRAPH + 1, metric="euclidean")
nn_model.fit(X_train_scaled.values)


def graph_features(query_df, is_train):
    """
    For each row, find its k nearest neighbors IN THE TRAIN SET and compute:
      - neighbor_default_rate: mean target of the k neighbors (leave-one-out
        for train rows, since a row's own record is in the index)
      - neighbor_feature_dist: mean distance to those neighbors (local outlier /
        density proxy -- atypical borrowers are often higher risk)
    """
    distances, indices = nn_model.kneighbors(query_df.values)
    if is_train:
        # drop self (distance 0, first column) so we don't leak the label
        distances, indices = distances[:, 1:], indices[:, 1:]
    else:
        distances, indices = distances[:, :K_NEIGHBORS_GRAPH], indices[:, :K_NEIGHBORS_GRAPH]

    neighbor_default_rate = y_train_arr[indices].mean(axis=1)
    neighbor_feature_dist = distances.mean(axis=1)
    return pd.DataFrame(
        {
            "graph_neighbor_default_rate": neighbor_default_rate,
            "graph_neighbor_avg_distance": neighbor_feature_dist,
        },
        index=query_df.index,
    )


train_graph_feats = graph_features(X_train_scaled, is_train=True)
test_graph_feats = graph_features(X_test_scaled, is_train=False)

X_train_final = pd.concat([X_train_enc, train_graph_feats], axis=1)
X_test_final = pd.concat([X_test_enc, test_graph_feats], axis=1)

print("Added graph features:", list(train_graph_feats.columns))
print(train_graph_feats.describe())

# ---------------------------------------------------------------
# Step 3: SMOTE oversampling on the (graph-augmented) training set only
# ---------------------------------------------------------------
smote = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = smote.fit_resample(X_train_final, y_train)
print(f"\nTrain size before SMOTE: {len(X_train_final)}, after: {len(X_train_res)}")
print(f"Class balance after SMOTE: {y_train_res.mean():.3f}")

# ---------------------------------------------------------------
# Step 4: XGBoost on raw + graph features, SMOTE-balanced
# ---------------------------------------------------------------
xgb_novel = xgb.XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="auc", random_state=RANDOM_STATE
)
xgb_novel.fit(X_train_res, y_train_res)
prob = xgb_novel.predict_proba(X_test_final)[:, 1]
pred = xgb_novel.predict(X_test_final)


def ks_statistic(y_true, y_prob):
    from scipy.stats import ks_2samp
    good = y_prob[y_true == 0]
    bad = y_prob[y_true == 1]
    return ks_2samp(good, bad).statistic


auc = roc_auc_score(y_test, prob)
gini = 2 * auc - 1
ks = ks_statistic(y_test.values, prob)
f1 = f1_score(y_test, pred)

print(f"\n== XGBoost + Graph Features + SMOTE (novelty) ==")
print(f"AUC={auc:.4f}  Gini={gini:.4f}  KS={ks:.4f}  F1(bad-risk)={f1:.4f}")

# feature importance -- confirm graph features are actually pulling weight
importances = pd.Series(xgb_novel.feature_importances_, index=X_train_final.columns)
print("\nTop 10 feature importances:")
print(importances.sort_values(ascending=False).head(10))

results = {
    "XGBoost + Graph Features + SMOTE (novelty)": {
        "AUC": auc, "Gini": gini, "KS": ks, "F1_bad_risk": f1
    }
}
with open("../results/novelty_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved -> novelty_results.json")
