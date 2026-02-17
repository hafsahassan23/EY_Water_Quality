import pandas as pd
import numpy as np

def create_features(df):

    # Month features
    df["Sample Date"] = pd.to_datetime(df["Sample Date"])
    df["month"] = df["Sample Date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Interaction features (climate × vegetation)
    if "ppt" in df.columns and "NDVI" in df.columns:
        df["ppt_ndvi"] = df["ppt"] * df["NDVI"]

    if "pet" in df.columns and "NDVI" in df.columns:
        df["pet_ndvi"] = df["pet"] * df["NDVI"]

    return df
