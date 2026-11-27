"""
preprocessor.py
===============
Cleans the raw DataFrame and prepares features/targets for modelling.

Covers Lab 6 (Pandas cleaning, filtering) plus the train/test prep used by
the classifier and neural network.

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""


# Fixed, consistent mapping between category text and numeric labels.
CATEGORY_TO_LABEL = {
    "Good": 0,
    "Moderate": 1,
    "Unhealthy": 2,
    "Hazardous": 3,
}
# Reverse mapping for friendly labels on plots/reports.
LABEL_TO_CATEGORY = {value: key for key, value in CATEGORY_TO_LABEL.items()}


def clean_data(df):
    """Remove duplicate rows and fill missing numeric values with the mean.

    Filling with the column mean keeps every row usable instead of dropping
    data, which matters for a small student dataset.

    Args:
        df (pandas.DataFrame): Raw dataset.

    Returns:
        pandas.DataFrame: Cleaned copy.
    """
    df = df.copy()   # Never mutate the caller's DataFrame

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[preprocessor] Dropped {before - len(df)} duplicate row(s).")

    numeric_cols = df.select_dtypes(include="number").columns
    missing_total = int(df[numeric_cols].isna().sum().sum())
    for column in numeric_cols:
        if df[column].isna().any():
            df[column] = df[column].fillna(df[column].mean())
    print(f"[preprocessor] Filled {missing_total} missing value(s) with means.")

    return df


def encode_categories(df):
    """Add a numeric 'category_label' column derived from 'aqi_category'.

    Args:
        df (pandas.DataFrame): Cleaned dataset.

    Returns:
        pandas.DataFrame: Dataset with the new numeric label column.
    """
    df = df.copy()
    df["category_label"] = df["aqi_category"].map(CATEGORY_TO_LABEL)
    print("[preprocessor] Encoded 'aqi_category' -> 'category_label'.")
    return df


def safe_stratify(y):
    """Return y for stratified splitting, or None if it is unsafe.

    train_test_split(stratify=...) crashes when any class has fewer than 2
    members. Pakistan's data has very few 'Good' days, so we only stratify
    when every class is large enough; otherwise we fall back to a plain split.

    Args:
        y (pandas.Series): The target labels.

    Returns:
        pandas.Series | None: y when safe to stratify, else None.
    """
    # value_counts().min() is the size of the smallest class.
    if y.value_counts().min() >= 2:
        return y
    print("[preprocessor] Rare class detected -> using non-stratified split.")
    return None


def feature_target_split(df, target_col, feature_cols=None):
    """Split a DataFrame into a feature matrix X and target vector y.

    Args:
        df (pandas.DataFrame): The dataset.
        target_col (str): Column to use as the target.
        feature_cols (list[str] | None): Feature columns; a sensible default
            set is used when None.

    Returns:
        tuple: (X DataFrame, y Series).
    """
    if feature_cols is None:
        feature_cols = ["temperature", "humidity", "wind_speed",
                        "pm25", "pm10", "no2"]
    # Guard against the target leaking into the features.
    feature_cols = [col for col in feature_cols if col != target_col]

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    print(f"[preprocessor] Split into X{X.shape} and target '{target_col}'.")
    return X, y


# Quick self-test.
if __name__ == "__main__":
    from data_loader import load_data
    data = encode_categories(clean_data(load_data()))
    X, y = feature_target_split(data, "category_label")
    print(X.head())
    print(y.value_counts())
