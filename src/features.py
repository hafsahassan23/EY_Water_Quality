import pandas as pd
import numpy as np

def create_features(df):

    df["Sample Date"] = pd.to_datetime(df["Sample Date"], dayfirst=True)

    # =====================
    # TIME FEATURES
    # =====================
    df["month"] = df["Sample Date"].dt.month
    df["year"] = df["Sample Date"].dt.year

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # =====================
    # CLIMATE INTERACTIONS
    # =====================
    if "pet" in df.columns:
        df["pet_log"] = np.log1p(df["pet"])
        df["pet_squared"] = df["pet"] ** 2
        df["pet_month"] = df["pet"] * df["month"]

    # =====================
    # VEGETATION INTERACTIONS
    # =====================
    if "NDVI" in df.columns:
        df["NDVI_squared"] = df["NDVI"] ** 2

    if "NDMI" in df.columns:
        df["NDMI_squared"] = df["NDMI"] ** 2

    if "NDVI" in df.columns and "pet" in df.columns:
        df["veg_stress"] = df["NDVI"] / (df["pet"] + 1)

    if "NDMI" in df.columns and "pet" in df.columns:
        df["moisture_stress"] = df["NDMI"] / (df["pet"] + 1)

    # =====================
    # GEOGRAPHIC FEATURES
    # =====================
    df["lat_lon_interaction"] = df["Latitude"] * df["Longitude"]
    df["lat_squared"] = df["Latitude"] ** 2
    df["lon_squared"] = df["Longitude"] ** 2

    # Region cluster proxy
    df["geo_cluster"] = (
        df["Latitude"].round(1).astype(str) +
        "_" +
        df["Longitude"].round(1).astype(str)
    ).astype("category").cat.codes

    return df
