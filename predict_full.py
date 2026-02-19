import pandas as pd
import numpy as np

from src.features import create_features
from src.drp_model import build_models

# =========================
# LOAD TRAIN DATA
# =========================
wq = pd.read_csv("data/water_quality_training_dataset.csv")
ls = pd.read_csv("data/landsat_features_training.csv")
tc = pd.read_csv("data/terraclimate_features_training.csv")

train = wq.merge(ls, on=["Latitude", "Longitude", "Sample Date"])
train = train.merge(tc, on=["Latitude", "Longitude", "Sample Date"])

train = create_features(train)

# =========================
# FEATURE SETUP
# =========================
drop_cols_common = [
    "Sample Date"
]

FEATURES = [col for col in train.columns if col not in [
    "Dissolved Reactive Phosphorus",
    "Total Alkalinity",
    "Electrical Conductance"
] + drop_cols_common]

X_full = train[FEATURES].fillna(train[FEATURES].median())

# =========================
# TRAIN FUNCTION
# =========================
def train_target(target_name):

    df = train.copy()

    # Remove top 2% outliers
    upper_limit = df[target_name].quantile(0.98)
    df = df[df[target_name] <= upper_limit]

    y = np.log1p(df[target_name])
    X = df[FEATURES].fillna(df[FEATURES].median())

    xgb, lgb, rf = build_models()

    xgb.fit(X, y)
    lgb.fit(X, y)
    rf.fit(X, y)

    return xgb, lgb, rf


# =========================
# TRAIN ALL TARGETS
# =========================
print("Training DRP...")
drp_models = train_target("Dissolved Reactive Phosphorus")

print("Training Total Alkalinity...")
alk_models = train_target("Total Alkalinity")

print("Training Electrical Conductance...")
ec_models = train_target("Electrical Conductance")

# =========================
# LOAD TEST DATA
# =========================
ls_test = pd.read_csv("data/landsat_features_validation.csv")
tc_test = pd.read_csv("data/terraclimate_features_validation.csv")
submission = pd.read_csv("data/submission_template.csv")

submission = pd.read_csv("data/submission_template.csv")

test = submission.merge(ls_test, on=["Latitude", "Longitude", "Sample Date"], how="left")
test = test.merge(tc_test, on=["Latitude", "Longitude", "Sample Date"], how="left")
test = create_features(test)

X_test = test[FEATURES].fillna(train[FEATURES].median())

# =========================
# PREDICT FUNCTION
# =========================
def predict_target(models):

    xgb, lgb, rf = models

    p1 = np.expm1(xgb.predict(X_test))
    p2 = np.expm1(lgb.predict(X_test))
    p3 = np.expm1(rf.predict(X_test))

    preds = (p1 + p2 + p3) / 3
    return np.clip(preds, 0, None)


# =========================
# MAKE PREDICTIONS
# =========================
submission["Dissolved Reactive Phosphorus"] = predict_target(drp_models)
submission["Total Alkalinity"] = predict_target(alk_models)
submission["Electrical Conductance"] = predict_target(ec_models)

submission.to_csv("submission_fix22.csv", index=False)

print("===================================")
print("Full submission saved as submission_fix22.csv")
print("===================================")
