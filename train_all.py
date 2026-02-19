import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

from src.features import create_features
from src.drp_model import build_models

# LOAD DATA
wq = pd.read_csv("data/water_quality_training_dataset.csv")
ls = pd.read_csv("data/landsat_features_training.csv")
tc = pd.read_csv("data/terraclimate_features_training.csv")

train = wq.merge(ls, on=["Latitude", "Longitude", "Sample Date"])
train = train.merge(tc, on=["Latitude", "Longitude", "Sample Date"])

train = create_features(train)

targets = [
    "Dissolved Reactive Phosphorus",
    "Total Alkalinity",
    "Electrical Conductance"
]

drop_cols = targets + ["Sample Date"]
FEATURES = [col for col in train.columns if col not in drop_cols]

groups = (
    train["Latitude"].round(2).astype(str) +
    "_" +
    train["Longitude"].round(2).astype(str)
)

gkf = GroupKFold(n_splits=5)

for target in targets:

    df = train.copy()

    upper_limit = df[target].quantile(0.98)
    df = df[df[target] <= upper_limit]

    y = np.log1p(df[target])
    X = df[FEATURES].fillna(df[FEATURES].median())

    scores = []

    for tr_idx, val_idx in gkf.split(X, y, groups.loc[df.index]):

        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        xgb, lgb, rf = build_models()

        xgb.fit(X_tr, y_tr)
        lgb.fit(X_tr, y_tr)
        rf.fit(X_tr, y_tr)

        p1 = np.expm1(xgb.predict(X_val))
        p2 = np.expm1(lgb.predict(X_val))
        p3 = np.expm1(rf.predict(X_val))

        preds = (p1 + p2 + p3) / 3
        true = np.expm1(y_val)

        scores.append(r2_score(true, preds))

    print("================================")
    print(target)
    print("CV R2:", np.mean(scores))
