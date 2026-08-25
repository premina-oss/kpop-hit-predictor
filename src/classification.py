import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CLEAN_CSV_PATH,
    MODEL_DIR,
    REPORT_DIR,
    FIGURE_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)

# FEATURES: Include "artist" as a CATEGORICAL variable
FEATURES = [
    "artist",
    "artist_experience",
    "release_year",
    "release_month",
    "duration_seconds",
    "genre",
    "album_type",
]

TARGET = "popularity_category"


def prepare_dataset(df):
    data = df.copy()

    if TARGET not in data.columns:
        raise ValueError("Popularity category does not exist.")

    # Drop rows where the target is NaN
    data = data.dropna(subset=[TARGET])

    # Only keep columns that have at least 1 non-null value
    available = [col for col in FEATURES if col in data.columns and data[col].notna().sum() > 0]

    if len(available) < 2:
        raise ValueError("Not enough features available.")

    X = data[available]
    y = data[TARGET].astype(str)

    if y.value_counts().min() < 5:
        print(f"WARNING: Class distribution is highly imbalanced: {y.value_counts().to_dict()}")

    return X, y, available


def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # THIS IS THE KEY CHANGE: OneHotEncoder now handles "artist" too
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

    return preprocessor


def evaluate_model(name, model, X_test, y_test):
    pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, average="weighted", zero_division=0
    )

    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, pred)

    return {
        "model": name,
        "accuracy": accuracy,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def run_classification():
    df = pd.read_csv(CLEAN_CSV_PATH)
    X, y, features = prepare_dataset(df)

    print(f"\nFeatures used: {features}")
    print(f"Number of samples: {len(X)}")

    # Split into Train/Test
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify
    )

    preprocessor = build_preprocessor(X)

    base_models = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            max_depth=3,
            min_samples_leaf=5,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            max_depth=5,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
    }

    fitted = {}
    evaluations = []
    cv_results = {}

    for name, estimator in base_models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_weighted")
        cv_results[name] = scores.mean()

        pipeline.fit(X_train, y_train)

        result = evaluate_model(name, pipeline, X_test, y_test)
        result["cv_f1_weighted_mean"] = scores.mean()
        result["cv_f1_weighted_std"] = scores.std()

        evaluations.append(result)
        fitted[name] = pipeline

        # Confusion matrix plot
        pred = pipeline.predict(X_test)
        disp = ConfusionMatrixDisplay.from_predictions(
            y_test, pred, xticks_rotation="vertical"
        )
        disp.ax_.set_title(f"{name} - Confusion Matrix")
        plt.tight_layout()

        safe_name = name.lower().replace(" ", "_")
        plt.savefig(FIGURE_DIR / f"14_confusion_{safe_name}.png", dpi=200)
        plt.close()

        # Extract feature importances safely
        if name in ["Decision Tree", "Random Forest"]:
            importances = pipeline.named_steps["model"].feature_importances_
            
            preprocessor_fitted = pipeline.named_steps["preprocessor"]
            
            # Get numeric feature names
            numeric_features = preprocessor_fitted.transformers_[0][2]
            
            # Get categorical feature names after one-hot encoding
            categorical_features = preprocessor_fitted.transformers_[1][2]
            onehot = preprocessor_fitted.named_transformers_["categorical"].named_steps["onehot"]
            categorical_encoded = list(onehot.get_feature_names_out(categorical_features))
            
            all_feature_names = numeric_features + categorical_encoded
            
            if len(all_feature_names) == len(importances):
                importance_df = pd.DataFrame({
                    "Feature": all_feature_names,
                    "Importance": importances
                }).sort_values("Importance", ascending=False)
                
                importance_df.to_csv(REPORT_DIR / f"feature_importances_{safe_name}.csv", index=False)
            else:
                print(f"Warning: Feature importance length mismatch for {name}")

    summary = pd.DataFrame([
        {
            "model": r["model"],
            "cv_f1_mean": r["cv_f1_weighted_mean"],
            "accuracy": r["accuracy"],
            "precision": r["precision_weighted"],
            "recall": r["recall_weighted"],
            "f1": r["f1_weighted"],
        }
        for r in evaluations
    ])

    summary.to_csv(REPORT_DIR / "classification_results.csv", index=False)

    best_name = summary.sort_values("cv_f1_mean", ascending=False).iloc[0]["model"]
    best_model = fitted[best_name]

    joblib.dump(best_model, MODEL_DIR / "best_classifier.joblib")
    joblib.dump(features, MODEL_DIR / "classifier_features.joblib")

    metadata = {
        "best_model": best_name,
        "features": features,
        "classes": sorted(y.unique().tolist()),
        "cv_results": cv_results,
    }

    with open(MODEL_DIR / "classifier_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(REPORT_DIR / "classification_full_results.json", "w", encoding="utf-8") as f:
        json.dump(evaluations, f, indent=2)

    return summary, best_model


if __name__ == "__main__":
    summary, model = run_classification()
    print(summary)