# Graph-Augmented Credit Risk Scoring & PD/ECL Estimation
### Baseline → novel feature engineering → ensemble, validated with rigorous CV, on the Statlog German Credit dataset

## 1. Motivation

Public credit-scoring repos almost universally stop at "encode features →
train XGBoost." The credit-risk research literature (AWS Labs' GraphSAGE
credit-scoring paper in *INFORMS Journal on Data Science*; Wang et al.'s
*"Temporal-Aware Graph Neural Network for Credit Risk Prediction"*, 2021;
recent hybrid-GNN + imbalance-correction papers) shows a borrower's
**neighbors** in a similarity/relationship graph carry predictive signal
that raw individual features miss. Training a full GNN needs a GPU and a
real relationship graph, which most datasets don't have.

This project asks: **can we get some of that relational signal cheaply, on
CPU, and does it actually hold up under rigorous, honest validation?** —
including reporting the version where it *didn't* work and explaining why,
since that's what real model-validation work looks like.

## 2. Data

**Statlog German Credit Data** (Prof. Hans Hofmann, University of Hamburg) —
the standard benchmark in the credit-scoring literature. 1,000 borrowers,
20 features (categorical + numeric: account status, credit history,
purpose, savings, employment duration, age, housing, etc.), binary target.
~30% bad-risk, a realistic moderate imbalance.

## 3. Method summary (see full walkthrough in `src/`)

| Stage | What it does | File |
|---|---|---|
| Baseline | LogReg / RandomForest / plain XGBoost | `baseline.py` |
| v1 novelty | k-NN graph-neighbor features (ordinal-encoded distance — **later found to be a bug**) + SMOTE / cost-sensitive weighting | `novelty.py`, `cv_comparison.py` |
| v2 novelty | **Fix**: one-hot-encoded distances for the graph (ordinal encoding fakes a numeric order on unordered categories and corrupts every neighbor distance) + inverse-distance-weighted aggregation + engineered features (`installment_burden`, `amount_per_dependent`) + tuned XGBoost | `cv_comparison_v2.py` |
| v3 final | 4-model ensemble: LogReg + RandomForest + XGBoost(v2) + **CatBoost** (native categorical handling, sidesteps the encoding issue entirely), simple probability average | `cv_comparison_v3.py` |
| PD/ECL | Isotonic calibration, 10-grade rating scale, Expected Credit Loss | `pd_calibration.py` → `pd_calibration_v2.py` → `pd_calibration_v3.py` |

All comparisons use **5-fold stratified CV repeated 5 times (25 runs)**,
with paired t-tests between versions on identical folds — because n=1,000
is small enough that a single train/test split is noisy and can mislead.

## 4. Results — the honest progression

| Version | AUC | Gini | KS | F1 (bad-risk) |
|---|---|---|---|---|
| Baseline (plain XGBoost) | 0.792 | 0.584 | 0.484 | 0.547 |
| v1 (buggy graph encoding) | 0.781 (n.s. ↓) | 0.562 | 0.465 | 0.577 (p<0.0001) |
| v2 (fixed encoding + tuning) | 0.792 (tied) | 0.584 | 0.470 | 0.592 (p=0.0003) |
| **v3 (4-model ensemble)** | **0.801** (p=0.047) | **0.603** (p=0.047) | 0.488 (n.s.) | **0.599** (p=0.0002) |

*(n.s. = not statistically significant; p-values are paired t-tests vs. the
immediately preceding or baseline version, computed on identical CV folds
— see `results/*_all_folds.csv` for the raw per-fold numbers.)*

**What actually happened, in order:**
1. The first version of the "novelty" (graph-neighbor features) improved
   minority-class F1 but showed a small, non-significant *dip* in AUC.
2. Investigating that dip found a real bug: the graph's neighbor-distance
   calculation used ordinal-encoded categoricals, which imposes a fake
   numeric order on unordered categories (e.g. `purpose`) and corrupts
   every distance in the graph.
3. Fixing it (one-hot distances) closed the AUC gap entirely — v2 tied the
   baseline on ranking power while keeping the F1 gain.
4. Adding CatBoost — which avoids the encoding problem altogether via
   native categorical handling — and ensembling it with the other three
   models gave a further, **statistically significant** lift on AUC, Gini,
   and F1 simultaneously, with no metric worse than baseline.

**Where this sits versus the literature:** loose single-split studies on
this exact dataset report AUC as high as 0.82–0.84, but a recent
leakage-free, rigorously validated benchmark on the same data found AUC
around 0.71 (95% CI 0.61–0.80) even with heavier resampling machinery. This
project's 0.801 CV-mean AUC sits at the upper end of what a rigorous
protocol can credibly claim on 1,000 rows — pushing further would mean
fitting noise, not signal.

![Final comparison](results/model_comparison_v3.png)

## 5. From classifier score to Probability of Default (PD)

A raw model score isn't a usable probability. `pd_calibration_v3.py`
wraps the full 4-model ensemble in a single scikit-learn-compatible
estimator, then:

1. **Calibrates** it with isotonic regression (Brier score 0.172 → 0.162,
   lower = better-calibrated).
2. **Buckets** borrowers into a 10-grade rating scale (Grade 1 = safest →
   Grade 10 = riskiest) that tracks observed default rates closely and
   near-monotonically:

   | Grade | Avg. PD | Observed default rate |
   |---|---|---|
   | 1 (safest) | 1.5% | 0.0% |
   | 5 | 21.8% | 32.0% |
   | 10 (riskiest) | 90.1% | 76.0% |

3. **Computes Expected Credit Loss**, IFRS 9-style: `ECL = PD × LGD × EAD`,
   using a stated 45% LGD assumption (typical for unsecured consumer
   credit — not fitted, since it's not in this dataset) and loan amount as
   EAD. Spread: **$13 → $2,036** average expected loss from Grade 1 to
   Grade 10.

![PD calibration](results/pd_calibration_v3.png)

## 6. How to run

```bash
pip install -r requirements.txt
cd src
python3 baseline.py              # baseline models
python3 cv_comparison_v3.py      # final rigorous CV comparison (~1-2 min on CPU)
python3 pd_calibration_v3.py     # PD calibration, rating grades, ECL
```

## 7. How to extend this further

- Swap the k-NN proxy graph for a **real relational graph** (co-signers,
  shared addresses, guarantor links) — this is where the GNN literature
  reports its bigger gains, and why a feature-similarity proxy graph tops
  out where it did here.
- Add SHAP explainability on the final ensemble for regulator-facing
  interpretability (IFRS 9 / Basel IRB models are required to be explainable).
- Try a real relationship-graph GNN (GraphSAGE/GAT) if a dataset with
  actual borrower connections is available — this is the natural next step
  the CPU-only proxy graph here was standing in for.

## Repo structure
```
├── README.md
├── requirements.txt
├── data/
│   └── GermanCredit.csv              # Statlog German Credit (public GitHub mirror)
├── src/
│   ├── baseline.py                   # LogReg / RF / plain XGBoost
│   ├── novelty.py                    # v1 single-split walkthrough (has the encoding bug, kept for the story)
│   ├── cv_comparison.py              # v1 rigorous CV
│   ├── cv_comparison_v2.py           # v2: fixed encoding, tuning
│   ├── cv_comparison_v3.py           # v3: final 4-model ensemble
│   ├── pd_calibration.py             # PD/ECL on v1 model
│   ├── pd_calibration_v2.py          # PD/ECL on v2 model
│   └── pd_calibration_v3.py          # PD/ECL on FINAL v3 ensemble (the one to read)
└── results/
    ├── model_comparison*.png / cv_*.csv     # metrics per version
    └── pd_calibration*.png / pd_rating_grades*.csv   # calibration + ECL per version
```
