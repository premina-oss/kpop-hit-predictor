from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd

from src.config import MODEL_DIR


MODEL_PATH = MODEL_DIR / "best_classifier.joblib"


def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. "
            "Run classification.py first."
        )
    return joblib.load(path)


def predict_song(
    features: Dict[str, Any],
    model=None
) -> Dict[str, Any]:
    if model is None:
        model = load_model()

    X = pd.DataFrame([features])

    prediction = model.predict(X)[0]

    result = {
        "prediction": str(prediction)
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[0]
        classes = model.classes_

        result["probabilities"] = {
            str(cls): float(prob)
            for cls, prob in zip(classes, probabilities)
        }

        result["confidence"] = float(
            probabilities.max()
        )

    return result


if __name__ == "__main__":
    example = {
        "artist_experience": 8,
        "release_year": 2026,
        "release_month": 8,
        "duration_seconds": 210,
        "genre": "k-pop",
        "album_type": "Album",
    }
    print(predict_song(example))