import pandas as pd
import numpy as np

from src.features import create_features
from src.drp_model import build_models

# =========================
# LOAD TRAINING DATA
# =========================
wq = pd.read_csv("data/water_quality_training_dataset.csv")
ls = pd.read_csv("data/landsat_features_training.csv")
tc = pd.read_csv("data/terraclimate_features_training.csv")

train = wq.merge(ls, on=["Latitude", "Longitude", "Sample Date"])
train = train.merge(tc, on=["Latitude", "Longitude", "Sample Date"])

train = create_features(train)

# Remove top 2% outliers (same as training file)
upper_limit = train["Dissolved Reactive Phosphorus"].quantile(0.98)
train = train[train["Dissolved Reactive Phosphorus"] <= upper_limit]

train["DRP_log"] = np.log1p(train["Dissolved Reactive Phosphorus"])

drop_cols = [
    "Dissolved Reactive Phosphorus",
    "Total Alkalinity",
    "Electrical Conductance",
    "DRP_log",
    "Sample Date"
]

FEATURES = [col for col in train.columns if col not in drop_cols]

X_train = train[FEATURES].fillna(train[FEATURES].median())
y_train = train["DRP_log"]

# =========================
# TRAIN FULL ENSEMBLE
# =========================
xgb, lgb, rf = build_models()

xgb.fit(X_train, y_train)
lgb.fit(X_train, y_train)
rf.fit(X_train, y_train)

# =========================
# LOAD TEST DATA
# =========================
ls_test = pd.read_csv("data/landsat_features_validation.csv")
tc_test = pd.read_csv("data/terraclimate_features_validation.csv")
submission = pd.read_csv("data/submission_template.csv")

test = ls_test.merge(tc_test, on=["Latitude", "Longitude", "Sample Date"])
test = create_features(test)

X_test = test[FEATURES].fillna(X_train.median())

# =========================
# PREDICT
# =========================
preds_xgb = np.expm1(xgb.predict(X_test))
preds_lgb = np.expm1(lgb.predict(X_test))
preds_rf  = np.expm1(rf.predict(X_test))

# Simple average ensemble
preds = (preds_xgb + preds_lgb + preds_rf) / 3
preds = np.clip(preds, 0, None)

submission["Dissolved Reactive Phosphorus"] = preds
# Simple baseline for other targets
submission["Total Alkalinity"] = 100  # placeholder reasonable value
submission["Electrical Conductance"] = 300  # placeholder reasonable value

submission.to_csv("submission_drp.csv", index=False)

print("===================================")
print("Submission saved as submission24_drp.csv")
print("Min prediction:", preds.min())
print("Max prediction:", preds.max())
print("===================================")
