from __future__ import annotations

import os
import json
from datetime import datetime
from typing import List

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib


DEFAULT_MODEL_DIR = "models"


def train_from_csv(csv_path: str, target_cols: List[str], model_dir: str = DEFAULT_MODEL_DIR) -> str:
    """
    Train a simple MLP regressor on the provided CSV.

    - csv_path: path to a CSV file (e.g., produced by app.data.collector.collect_session)
    - target_cols: list of column names to predict

    Returns the path to the saved model.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    os.makedirs(model_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    available = set(df.columns)
    missing = [c for c in target_cols if c not in available]
    if missing:
        raise ValueError(f"Missing target columns in CSV: {missing}. Available: {sorted(available)}")

    # Simple heuristic: features are all numeric columns except timestamp + targets
    non_feature_cols = set(target_cols) | {"timestamp_iso"}
    feature_cols = [c for c in df.columns if c not in non_feature_cols]

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[target_cols].to_numpy(dtype=np.float32)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(64, 64),
                    activation="relu",
                    solver="adam",
                    random_state=42,
                    max_iter=500,
                    learning_rate_init=1e-3,
                ),
            ),
        ]
    )

    # MLPRegressor supports multi-target if y is 2D
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_val)
    score = r2_score(y_val, y_pred, multioutput="variance_weighted")
    print(f"Validation R^2: {score:.3f}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(model_dir, f"mlp_params_{ts}.joblib")
    joblib.dump(pipe, model_path)

    meta = {
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "created_at": ts,
        "r2_val": float(score),
    }
    with open(os.path.join(model_dir, f"mlp_params_{ts}.metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return model_path
