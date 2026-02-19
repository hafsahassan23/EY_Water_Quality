import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

from src.features import create_features
from src.drp_model import build_models

# =========================
# LOAD DATA
# =========================
wq = pd.read_csv("data/water_quality_training_dataset.csv")
ls = pd.read_csv("data/landsat_features_training.csv")
tc = pd.read_csv("data/terraclimate_features_training.csv")

# Merge
train = wq.merge(ls, on=["Latitude", "Longitude", "Sample Date"])
train = train.merge(tc, on=["Latitude", "Longitude", "Sample Date"])

# =========================
# FEATURE ENGINEERING
# =========================
train = create_features(train)

# =========================
# REMOVE EXTREME OUTLIERS (Top 2%)
# =========================
upper_limit = train["Dissolved Reactive Phosphorus"].quantile(0.98)
train = train[train["Dissolved Reactive Phosphorus"] <= upper_limit]

# =========================
# TARGET TRANSFORM
# =========================
train["DRP_log"] = np.log1p(train["Dissolved Reactive Phosphorus"])

# =========================
# FEATURE SELECTION
# =========================
drop_cols = [
    "Dissolved Reactive Phosphorus",
    "Total Alkalinity",
    "Electrical Conductance",
    "DRP_log",
    "Sample Date"
]

FEATURES = [col for col in train.columns if col not in drop_cols]

X = train[FEATURES].fillna(train[FEATURES].median())
y = train["DRP_log"]

# =========================
# GROUP DEFINITION
# =========================
groups = (
    train["Latitude"].round(2).astype(str) +
    "_" +
    train["Longitude"].round(2).astype(str)
)

gkf = GroupKFold(n_splits=5)

scores = []

# =========================
# TRAINING LOOP
# =========================
for tr_idx, val_idx in gkf.split(X, y, groups):

    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    xgb, lgb, rf = build_models()

    xgb.fit(X_tr, y_tr)
    lgb.fit(X_tr, y_tr)
    rf.fit(X_tr, y_tr)

    preds_xgb = np.expm1(xgb.predict(X_val))
    preds_lgb = np.expm1(lgb.predict(X_val))
    preds_rf  = np.expm1(rf.predict(X_val))

    
    preds = (
    0.5 * preds_xgb +
    0.3 * preds_lgb +
    0.2 * preds_rf
)

    preds = np.clip(preds, 0, None)

    true = np.expm1(y_val)

    score = r2_score(true, preds)
    scores.append(score)

print("===================================")
print("DRP Group CV R2:", np.mean(scores))
print("===================================")
