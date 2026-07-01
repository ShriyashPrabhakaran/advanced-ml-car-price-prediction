# UK Used-Car Price Prediction — Advanced ML Pipeline

An end-to-end machine learning pipeline that predicts used-car prices from ~400,000 UK
listings. Built as a 10-stage workflow covering data cleaning, encoder benchmarking,
automated feature selection, tree ensembles, ensembling, explainability and
dimensionality reduction.

**Best model — Voting ensemble (RF + XGBoost + LightGBM): RMSE £3,912 · R² 0.927 · MAPE 16.1%**

---

## Problem

Pricing a used car is hard: value swings with age, mileage, brand, fuel type and spec.
This project builds regression models that estimate a fair market price and, just as
importantly, explains *which* factors move that price — useful for both sellers and buyers.

## Dataset

- ~400,000 UK used-car records
- Features: registration year, mileage, fuel type, transmission, engine size, body type,
  make and model
- Target: price (modelled on a log-transformed target to stabilise variance)

## Pipeline

| Stage | What it does |
|-------|--------------|
| 1. EDA & cleaning | Flags suspicious `mileage = 0` rows, trims price outliers (bottom 0.1% / top 1%), hierarchical imputation (model → make → overall) |
| 2. Encoder comparison | Benchmarks OneHot, Target, Ordinal and a Hybrid encoder on the same model to justify the encoding choice empirically |
| 3. Feature selection | RFE reduces 11 → 7 features with a stability check across seeds |
| 4. Tree ensembles | Random Forest, XGBoost, LightGBM |
| 5. Ensemble of ensembles | Voting (averaging) and Stacking (Ridge meta-learner) |
| 6. Feature importance | Ranks the strongest price drivers |
| 7. Explainability | SHAP values and partial dependence plots |
| 8. PCA | Linear dimensionality reduction |
| 9. Isomap | Non-linear dimensionality reduction |
| 10. Polynomial regression & K-Means | Curvature modelling and clustering for feature engineering |

## Results (validation set)

| Model | RMSE (£) | R² | MAPE |
|-------|---------:|----:|-----:|
| **Voting (averaging)** | **3,912** | **0.927** | **16.1%** |
| Stacking (Ridge meta) | 4,051 | 0.923 | 16.7% |

Encoder study: the **Hybrid** encoder (OneHot for low-cardinality, TargetEncoder for
high-cardinality) won on every axis — lowest RMSE (£4,477), highest R² (0.911), fewest
features and smallest memory footprint.

## Key insights

- Vehicle **age** and **mileage** dominate price; brand and body type add meaningful lift.
- Ensembling RF + XGBoost + LightGBM pushes R² above 0.92 — past the "professional grade" line.
- Empirically comparing encoders beats defaulting to OneHot: the hybrid approach avoided a
  1,000+ column blow-up while keeping accuracy.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · category_encoders · SHAP ·
Matplotlib · Seaborn

## Run it

```bash
pip install -r requirements.txt
jupyter notebook used_car_price_prediction.ipynb
```

Or open the notebook directly in Google Colab.

---

*Built by [Shriyash Prabhakaran](https://github.com/ShriyashPrabhakaran) — MSc Data Science, Manchester Metropolitan University.*
