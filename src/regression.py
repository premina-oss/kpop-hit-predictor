import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CLEAN_CSV_PATH,
    MODEL_DIR,
    REPORT_DIR,
    FIGURE_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)


TARGET = "artist_popularity"

FEATURES = [
    "artist_experience",
    "release_year",
    "release_month",
    "duration_seconds",
    "member_count",
    "debut_year",
    "genre",
    "album_type",
]


def build_preprocessor(X):
    numeric = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical = [
        c for c in X.columns
        if c not in numeric
    ]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def run_regression():
    df = pd.read_csv(CLEAN_CSV_PATH)

    if TARGET not in df.columns:
        print("Regression skipped: popularity metric is absent.")
        return None

    data = df.dropna(subset=[TARGET]).copy()

    if len(data) < 20:
        print("Regression skipped: fewer than 20 valid target records.")
        return None

    features = [
        c for c in FEATURES
        if c in data.columns
    ]

    if len(features) < 2:
        print("Regression skipped: insufficient features.")
        return None

    X = data[features]
    y = pd.to_numeric(data[TARGET], errors="coerce")

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
    }

    results = []
    fitted = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X)),
            ("model", estimator),
        ])

        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        mse = mean_squared_error(y_test, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, pred)

        results.append({
            "model": name,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
        })

        fitted[name] = pipeline

        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, pred, alpha=0.7)
        minimum = min(y_test.min(), pred.min())
        maximum = max(y_test.max(), pred.max())
        plt.plot(
            [minimum, maximum],
            [minimum, maximum],
            linestyle="--"
        )
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title(f"{name}: Actual vs Predicted")
        plt.tight_layout()

        safe = name.lower().replace(" ", "_")
        plt.savefig(
            FIGURE_DIR / f"regression_{safe}.png",
            dpi=200
        )
        plt.close()

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        REPORT_DIR / "regression_results.csv",
        index=False
    )

    best_name = results_df.sort_values(
        "rmse"
    ).iloc[0]["model"]

    joblib.dump(
        fitted[best_name],
        MODEL_DIR / "best_regressor.joblib"
    )

    with open(
        MODEL_DIR / "regressor_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            {
                "target": TARGET,
                "features": features,
                "best_model": best_name,
            },
            f,
            indent=2
        )

    return results_df


if __name__ == "__main__":
    print(run_regression())
