import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.config import (
    CLEAN_CSV_PATH,
    FIGURE_DIR,
    MODEL_DIR,
    REPORT_DIR,
)
from src.prediction import predict_song


st.set_page_config(
    page_title="K-pop Hit Predictor",
    page_icon="🎵",
    layout="wide"
)

st.title("🎵 K-pop Hit Predictor")
st.caption(
    "Web Scraping • Data Mining • Machine Learning • Visualization"
)


@st.cache_data
def load_data():
    if not CLEAN_CSV_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(CLEAN_CSV_PATH)


@st.cache_resource
def load_classifier():
    path = MODEL_DIR / "best_classifier.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


df = load_data()

pages = [
    "Home",
    "Dataset Overview",
    "K-pop Trends",
    "Data Mining Results",
    "Model Performance",
    "Hit Predictor",
]

page = st.sidebar.radio(
    "Navigation",
    pages
)


if page == "Home":
    st.header("Discovering patterns behind successful K-pop songs")

    st.write(
        "This university Data Mining project collects publicly available "
        "K-pop metadata, cleans it, explores trends, applies data-mining "
        "techniques, trains machine-learning models, and provides an "
        "interactive popularity predictor."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Songs",
            len(df)
        )

    with col2:
        st.metric(
            "Artists",
            df["artist"].nunique()
            if "artist" in df.columns else 0
        )

    with col3:
        st.metric(
            "Release years",
            df["release_year"].nunique()
            if "release_year" in df.columns else 0
        )

    st.info(
        "Prediction quality depends on the actual collected dataset. "
        "The application does not invent missing popularity information."
    )


elif page == "Dataset Overview":
    st.header("Dataset Overview")

    if df.empty:
        st.warning("Run the data collection and preprocessing pipeline first.")
    else:
        st.dataframe(
            df.head(100),
            use_container_width=True
        )

        st.subheader("Missing Values")
        missing = (
            df.isna()
            .sum()
            .sort_values(ascending=False)
            .to_frame("missing_values")
        )
        st.dataframe(
            missing,
            use_container_width=True
        )

        st.subheader("Summary Statistics")
        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )


elif page == "K-pop Trends":
    st.header("K-pop Trends")

    if df.empty:
        st.warning("No processed dataset found.")
    else:
        numeric_columns = [
            c for c in [
                "artist_popularity",
                "youtube_views",
                "youtube_likes",
                "chart_position",
                "duration_seconds",
            ]
            if c in df.columns and df[c].notna().sum() > 0
        ]

        if numeric_columns:
            selected = st.selectbox(
                "Numerical variable",
                numeric_columns
            )
            st.bar_chart(
                df[selected].dropna().head(100)
            )

        if "release_year" in df.columns:
            year_counts = (
                df["release_year"]
                .dropna()
                .astype(int)
                .value_counts()
                .sort_index()
            )
            st.subheader("Songs by Release Year")
            st.line_chart(year_counts)

        if "artist" in df.columns:
            st.subheader("Top Artists by Dataset Representation")
            top = df["artist"].value_counts().head(20)
            st.bar_chart(top)


elif page == "Data Mining Results":
    st.header("Data Mining Results")

    tabs = st.tabs([
        "Clustering",
        "Association Rules",
    ])

    with tabs[0]:
        path = REPORT_DIR / "cluster_statistics.csv"
        if path.exists():
            st.dataframe(
                pd.read_csv(path),
                use_container_width=True
            )
        else:
            st.info("Run clustering first.")

        image = FIGURE_DIR / "13_kmeans_clusters.png"
        if image.exists():
            st.image(
                str(image),
                caption="K-Means clusters"
            )

    with tabs[1]:
        path = REPORT_DIR / "association_rules.csv"
        if path.exists():
            rules = pd.read_csv(path)
            st.dataframe(
                rules.head(30),
                use_container_width=True
            )
        else:
            st.info(
                "Association rules require enough records and "
                "a valid popularity category."
            )


elif page == "Model Performance":
    st.header("Model Performance")

    classification_file = REPORT_DIR / "classification_results.csv"

    if classification_file.exists():
        results = pd.read_csv(classification_file)
        st.subheader("Classification")
        st.dataframe(
            results,
            use_container_width=True
        )

    regression_file = REPORT_DIR / "regression_results.csv"

    if regression_file.exists():
        results = pd.read_csv(regression_file)
        st.subheader("Regression")
        st.dataframe(
            results,
            use_container_width=True
        )

    metadata_file = MODEL_DIR / "classifier_metadata.json"

    if metadata_file.exists():
        metadata = json.loads(
            metadata_file.read_text(
                encoding="utf-8"
            )
        )
        st.subheader("Best Classifier")
        st.success(
            metadata.get("best_model", "Unknown")
        )


elif page == "Hit Predictor":
    st.header("🎯 K-pop Hit Predictor")

    model = load_classifier()

    if model is None:
        st.warning(
            "No trained classifier is available. "
            "Run the full pipeline first."
        )
    else:
        c1, c2 = st.columns(2)

        with c1:
            artist_experience = st.number_input(
                "Artist experience (years)",
                min_value=0.0,
                max_value=100.0,
                value=5.0
            )

            release_year = st.number_input(
                "Release year",
                min_value=1950,
                max_value=2100,
                value=2026
            )

            release_month = st.slider(
                "Release month",
                1,
                12,
                8
            )

            duration = st.number_input(
                "Song duration (seconds)",
                min_value=30.0,
                max_value=900.0,
                value=210.0
            )

        with c2:
            artist_name = st.text_input(
                "Artist name",
                value="BTS"
            )

            genre = st.text_input(
                "Genre",
                value="k-pop"
            )

            album_type = st.selectbox(
                "Album type",
                [
                    "Single",
                    "Album",
                    "EP",
                    "Compilation",
                    "Unknown"
                ]
            )

        if st.button(
            "Predict Popularity",
            type="primary"
        ):
            features = {
                "artist": artist_name,
                "artist_experience": artist_experience,
                "release_year": release_year,
                "release_month": release_month,
                "duration_seconds": duration,
                "genre": genre,
                "album_type": album_type,
            }

            try:
                result = predict_song(
                    features,
                    model=model
                )

                prediction = result["prediction"]

                if prediction == "HIGH":
                    st.success(
                        f"Predicted Popularity: {prediction}"
                    )
                elif prediction == "MEDIUM":
                    st.warning(
                        f"Predicted Popularity: {prediction}"
                    )
                else:
                    st.error(
                        f"Predicted Popularity: {prediction}"
                    )

                if "confidence" in result:
                    st.metric(
                        "Prediction confidence",
                        f"{result['confidence'] * 100:.2f}%"
                    )

                if "probabilities" in result:
                    st.subheader("Prediction Probabilities")
                    probabilities = pd.Series(
                        result["probabilities"]
                    )
                    st.bar_chart(probabilities)

            except Exception as exc:
                st.error(
                    f"Prediction failed: {exc}"
                )