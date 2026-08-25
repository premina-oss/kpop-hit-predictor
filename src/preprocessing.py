import re
from typing import List

import numpy as np
import pandas as pd

from src.config import CSV_PATH, CLEAN_CSV_PATH, RANDOM_STATE
from src.db import insert_dataframe
from src.config import DB_PATH
from src.artist_popularity import get_artist_popularity


NUMERIC_COLUMNS = [
    "release_year",
    "release_month",
    "duration_seconds",
    "youtube_views",
    "youtube_likes",
    "chart_position",
    "artist_popularity",
    "member_count",
    "debut_year",
]


def clean_text(value):
    if pd.isna(value):
        return value
    value = str(value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    data = data.drop_duplicates(
        subset=["recording_mbid"],
        keep="first"
    )

    text_columns = [
        "song_title",
        "artist",
        "album",
        "genre",
        "album_type",
        "artist_country",
    ]

    for column in text_columns:
        if column in data.columns:
            data[column] = data[column].map(clean_text)

    for column in NUMERIC_COLUMNS:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    if "release_date" in data.columns:
        data["release_date"] = pd.to_datetime(
            data["release_date"],
            errors="coerce"
        )

    if "duration_seconds" in data.columns:
        data.loc[
            (data["duration_seconds"] < 30)
            | (data["duration_seconds"] > 900),
            "duration_seconds"
        ] = np.nan

    # Derive date fields again from the parsed date.
    if "release_date" in data.columns:
        data["release_year"] = data["release_date"].dt.year
        data["release_month"] = data["release_date"].dt.month

    # Artist experience.
    if "debut_year" in data.columns and "release_year" in data.columns:
        data["artist_experience"] = (
            data["release_year"] - data["debut_year"]
        )
        data.loc[
            data["artist_experience"] < 0,
            "artist_experience"
        ] = np.nan
    else:
        data["artist_experience"] = np.nan

    # Missing categorical values are explicit rather than silently deleted.
    for column in ["genre", "album_type", "artist_country"]:
        if column in data.columns:
            data[column] = data[column].fillna("Unknown")

    # Do not invent popularity/chart values.
    # Numeric missing values are left as NaN for model pipelines to impute.

    data = data.reset_index(drop=True)
    return data

def create_popularity_target(
    df: pd.DataFrame,
    source_column: str = "artist_popularity",
) -> pd.DataFrame:
    data = df.copy()

    # STEP 1: Fill artist_popularity using the manual map if it's missing
    if "artist" in data.columns and "artist_popularity" in data.columns:
        for idx, row in data.iterrows():
            if pd.isna(row["artist_popularity"]):
                data.at[idx, "artist_popularity"] = get_artist_popularity(row["artist"])

    # A popularity target requires an actual continuous popularity metric.
    if source_column not in data.columns or data[source_column].notna().sum() < 10:
        source_column = "chart_position"

    if source_column not in data.columns:
        data["popularity_category"] = pd.Series(
            [np.nan] * len(data), dtype="object", index=data.index
        )
        return data

    metric = pd.to_numeric(data[source_column], errors="coerce")
    valid = metric.notna()

    if valid.sum() < 10:
        data["popularity_category"] = pd.Series(
            [np.nan] * len(data), dtype="object", index=data.index
        )
        return data

    if source_column == "chart_position":
        score = -metric
    else:
        score = metric

    q1, q2 = score[valid].quantile([1 / 3, 2 / 3])

    data["popularity_category"] = pd.Series(
        [np.nan] * len(data), dtype="object", index=data.index
    )
    data.loc[valid & (score <= q1), "popularity_category"] = "LOW"
    data.loc[valid & (score > q1) & (score <= q2), "popularity_category"] = "MEDIUM"
    data.loc[valid & (score > q2), "popularity_category"] = "HIGH"

    return data

    if source_column == "chart_position":
        score = -metric
    else:
        score = metric

    q1, q2 = score[valid].quantile([1 / 3, 2 / 3])

    data["popularity_category"] = pd.Series(
        [np.nan] * len(data), dtype="object", index=data.index
    )
    data.loc[valid & (score <= q1), "popularity_category"] = "LOW"
    data.loc[valid & (score > q1) & (score <= q2), "popularity_category"] = "MEDIUM"
    data.loc[valid & (score > q2), "popularity_category"] = "HIGH"

    return data


def process_data():
    df = pd.read_csv(CSV_PATH)
    cleaned = clean_dataframe(df)
    cleaned = create_popularity_target(cleaned)

    cleaned.to_csv(
        CLEAN_CSV_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    insert_dataframe(cleaned, DB_PATH)

    return cleaned


if __name__ == "__main__":
    result = process_data()
    print(result.info())
    print(f"Saved: {CLEAN_CSV_PATH}")