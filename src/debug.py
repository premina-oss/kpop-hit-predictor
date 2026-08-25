import pandas as pd
import joblib
from src.config import MODEL_DIR, CLEAN_CSV_PATH

# Step 3: Check the training data
print("=== STEP 3: Checking Training Data ===")
df = pd.read_csv(CLEAN_CSV_PATH)
df = df.dropna(subset=['popularity_category'])
print(df[['artist_experience', 'release_year', 'release_month', 'duration_seconds', 'member_count', 'debut_year', 'genre', 'album_type']].head(10))
print("\nClass Distribution:\n", df['popularity_category'].value_counts())

# Step 4: Debug the prediction
print("\n=== STEP 4: Debugging Prediction ===")
model = joblib.load(MODEL_DIR / "best_classifier.joblib")
features = joblib.load(MODEL_DIR / "classifier_features.joblib")

example = {
    "artist_experience": 8,
    "release_year": 2026,
    "release_month": 8,
    "duration_seconds": 210,
    "member_count": 7,
    "debut_year": 2018,
    "genre": "k-pop",
    "album_type": "Single",
}

X_new = pd.DataFrame([example])
X_new = X_new[features]

print("Input features passed to model:")
print(X_new)

pred = model.predict(X_new)
prob = model.predict_proba(X_new)

print("\nPrediction:", pred[0])
print("Probabilities:", dict(zip(model.classes_, prob[0])))