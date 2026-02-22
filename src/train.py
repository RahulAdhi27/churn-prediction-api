from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .preprocess import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    get_raw_data_for_pipeline,
)

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"

def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore", sparse_output=False
    )

    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }


def train_and_evaluate() -> Pipeline:
    X_train, X_val, y_train, y_val = get_raw_data_for_pipeline()

    preprocessor = build_preprocessor()

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "xgboost": XGBClassifier(
            n_estimators=100, random_state=42, eval_metric="logloss"
        ),
    }

    best_pipeline = None
    best_score = -1
    best_name = None

    print("Training and evaluating models...\n")

    for name, model in models.items():
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_val)
        metrics = evaluate_model(y_val.values, y_pred)

        print(f"{name.replace('_', ' ').title()}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}\n")

        combined_score = (metrics["precision"] + metrics["recall"]) / 2
        if combined_score > best_score:
            best_score = combined_score
            best_pipeline = pipeline
            best_name = name

    print(f"Best model: {best_name.replace('_', ' ').title()}")
    return best_pipeline


def save_model(pipeline: Pipeline, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"\nModel saved to {path}")


def main() -> None:
    pipeline = train_and_evaluate()
    save_model(pipeline)


if __name__ == "__main__":
    main()
