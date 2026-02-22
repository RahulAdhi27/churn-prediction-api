from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data(file_path: Path = DATASET_PATH) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    df = pd.read_csv(file_path)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    df = df.dropna()

    return df


def encode_categorical_features(
    X: pd.DataFrame, fit: bool = True, encoder=None
) -> tuple[pd.DataFrame, OneHotEncoder | None]:
    if fit:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded = encoder.fit_transform(X[CATEGORICAL_FEATURES])
        cat_feature_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    else:
        if encoder is None:
            raise ValueError("Encoder must be provided when fit=False")
        encoded = encoder.transform(X[CATEGORICAL_FEATURES])
        cat_feature_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES)

    encoded_df = pd.DataFrame(
        encoded, columns=cat_feature_names, index=X.index
    )
    numeric_df = X[NUMERIC_FEATURES].copy()
    result = pd.concat([numeric_df, encoded_df], axis=1)

    return result, encoder if fit else None


def get_processed_data(
    test_size: float = 0.2,
    random_state: int = 42,
    file_path: Path = DATASET_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = load_data(file_path)

    df = handle_missing_values(df)

    df = df.drop(columns=[ID_COLUMN])

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    X_encoded, _ = encode_categorical_features(X, fit=True)

    scaler = StandardScaler()
    X_encoded[NUMERIC_FEATURES] = scaler.fit_transform(X_encoded[NUMERIC_FEATURES])

    X_train, X_val, y_train, y_val = train_test_split(
        X_encoded, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_val, y_train, y_val


def get_raw_data_for_pipeline(
    test_size: float = 0.2,
    random_state: int = 42,
    file_path: Path = DATASET_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = load_data(file_path)
    df = handle_missing_values(df)
    df = df.drop(columns=[ID_COLUMN])

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_val, y_train, y_val
