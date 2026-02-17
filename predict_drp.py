import pandas as pd
import numpy as np

from src.features import create_features
from src.drp_model import build_model

# Load training data
wq = pd.read_csv("data/water_quality_training_dataset.csv")
ls = pd.read_csv("data/landsat_features_training.csv")
tc = pd.read_csv("data/terraclimate_features_training.csv")

train = wq.merge(ls, on=["Latitude", "Longitude", "Sample Date"])
train = train.merge(tc, on=["Latitude", "Longitude", "Sample Date"])

train = create_features(train)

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

# Train full model
model = build_model()
model.fit(X_train, y_train)

# Load test data
ls_test = pd.read_csv("data/landsat_features_validation.csv")
tc_test = pd.read_csv("data/terraclimate_features_validation.csv")
submission = pd.read_csv("data/submission_template.csv")

test = ls_test.merge(tc_test, on=["Latitude", "Longitude", "Sample Date"])
test = create_features(test)

X_test = test[FEATURES].fillna(X_train.median())

# Predict
preds = np.expm1(model.predict(X_test))
preds = np.clip(preds, 0, None)

submission["Dissolved Reactive Phosphorus"] = preds
submission.to_csv("submission_drp.csv", index=False)

print("Submission saved successfully ✅")
