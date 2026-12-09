
import pandas as pd
import numpy as np


FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]

TARGET = "MedHouseVal"


def validate_data(df):

    # 1. Check empty dataset
    if df.empty:
        raise ValueError("Dataset is empty")

    # 2. Check required columns
    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # 3. Check data types
    for col in required_columns:

        if not pd.api.types.is_numeric_dtype(df[col]):

            raise ValueError(
                f"Column {col} must be numeric"
            )

    # 4. Check infinite values
    if np.isinf(df[required_columns]).any().any():

        raise ValueError(
            "Dataset contains infinite values"
        )

    # 5. Check missing values
    missing_ratio = df[required_columns].isna().mean()

    if (missing_ratio > 0.05).any():

        raise ValueError(
            "Missing values exceed 5%"
        )

    # 6. Check positive values
    positive_columns = [
        "AveRooms",
        "Population",
        "AveOccup",
        TARGET
    ]

    for col in positive_columns:

        if (df[col] <= 0).any():

            raise ValueError(
                f"Column {col} must be positive"
            )

    # 7. Check non-negative values
    for col in ["MedInc", "HouseAge", "AveBedrms"]:

        if (df[col] < 0).any():

            raise ValueError(
                f"Column {col} cannot be negative"
            )

    # 8. Check geographic coordinates
    if not df["Latitude"].dropna().between(-90, 90).all():
        raise ValueError("Invalid latitude")

    if not df["Longitude"].dropna().between(-180, 180).all():
        raise ValueError("Invalid longitude")

    # 9. Target cannot contain missing values
    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values")

    print("Data validation passed")

    return True
