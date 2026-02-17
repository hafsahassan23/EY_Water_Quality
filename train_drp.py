import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

from src.features import create_features
from src.drp_model import build_model

# Load data
wq = pd.read_csv("data/water_quality_training_dataset.csv")
ls = pd.read_csv("data/landsat_features_training.csv")
tc = pd.read_csv("data/terraclimate_features_training.csv")

# Merge
train = wq.merge(ls, on=["Latitude", "Longitude", "Sample Date"])
train = train.merge(tc, on=["Latitude", "Longitude", "Sample Date"])

# Feature engineering
train = create_features(train)

# Target log transform
train["DRP_log"] = np.log1p(train["Dissolved Reactive Phosphorus"])

# Features
drop_cols = [
    "Dissolved Reactive Phosphorus",
    "Total Alkalinity",
    "Electrical Conductance",
    "DRP_log",
    "Sample Date"
]


FEATURES = [col for col in train.columns if col not in drop_cols]

# KU DAR LAT & LON (important!)
FEATURES = FEATURES + ["Latitude", "Longitude"]

FEATURES = [col for col in train.columns if col not in drop_cols]

X = train[FEATURES].fillna(train[FEATURES].median())
y = train["DRP_log"]

# Group by location
groups = train["Latitude"].round(2).astype(str) + "_" + train["Longitude"].round(2).astype(str)

gkf = GroupKFold(n_splits=5)

scores = []

for tr_idx, val_idx in gkf.split(X, y, groups):

    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    model = build_model()
    model.fit(X_tr, y_tr)

    preds = np.expm1(model.predict(X_val))
    true = np.expm1(y_val)

    score = r2_score(true, preds)
    scores.append(score)

print("DRP Group CV R2:", np.mean(scores))
