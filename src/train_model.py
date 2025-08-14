import argparse
import os
import json
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from cleaning import load_and_clean, build_metadata, save_metadata


DEFAULT_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), "quikr_car.csv")
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
DEFAULT_MODEL_PATH = os.path.join(DEFAULT_MODEL_DIR, "car_price_model.joblib")
DEFAULT_META_PATH = os.path.join(DEFAULT_MODEL_DIR, "metadata.json")


def build_pipeline(categorical_features, numeric_features) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                categorical_features,
            ),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        max_depth=None,
        min_samples_leaf=1,
    )

    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    return pipe


def train(csv_path: str = DEFAULT_CSV, model_path: str = DEFAULT_MODEL_PATH, meta_path: str = DEFAULT_META_PATH) -> Tuple[Pipeline, dict]:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    df = load_and_clean(csv_path)

    feature_cols = ["name", "company", "year", "kms_driven", "fuel_type"]
    target_col = "Price"

    X = df[feature_cols]
    y = df[target_col].astype(float)

    cat_features = ["name", "company", "fuel_type"]
    num_features = ["year", "kms_driven"]

    pipe = build_pipeline(cat_features, num_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"Test MAE: {mae:,.0f}")
    print(f"Test R2: {r2:.3f}")

    # Save model
    joblib.dump(pipe, model_path)

    # Save metadata
    meta = build_metadata(df)
    save_metadata(meta, meta_path)

    return pipe, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train car price prediction model")
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV, help="Path to quikr_car.csv")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Output model path")
    parser.add_argument("--meta", type=str, default=DEFAULT_META_PATH, help="Output metadata path")
    args = parser.parse_args()

    train(args.csv, args.model, args.meta)
