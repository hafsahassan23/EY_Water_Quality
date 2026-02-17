from xgboost import XGBRegressor

def build_model():

    model = XGBRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.5,
        n_jobs=-1,
        random_state=42
    )

    return model

