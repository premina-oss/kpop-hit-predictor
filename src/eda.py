import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CLEAN_CSV_PATH, FIGURE_DIR, REPORT_DIR


def save_interpretation(name, text):
    path = REPORT_DIR / "eda_interpretations.json"

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}

    data[name] = text

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def plot_top_artists(df):
    if "artist" not in df.columns:
        return

    counts = df["artist"].value_counts().head(20)

    plt.figure(figsize=(11, 7))
    counts.sort_values().plot(kind="barh")
    plt.title("Top 20 Artists by Number of Songs in Dataset")
    plt.xlabel("Number of songs")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "01_top_artists.png", dpi=200)
    plt.close()

    save_interpretation(
        "top_artists",
        "This chart shows which artists have the largest representation "
        "in the collected dataset. It describes dataset composition and "
        "should not be interpreted as popularity by itself."
    )


def plot_top_songs(df):
    column = "artist_popularity"
    if column not in df.columns or df[column].notna().sum() == 0:
        return

    data = df.nlargest(20, column)[
        ["song_title", "artist", column]
    ].copy()

    labels = data["artist"] + " - " + data["song_title"]

    plt.figure(figsize=(11, 8))
    plt.barh(labels.iloc[::-1], data[column].iloc[::-1])
    plt.title("Top 20 Songs by Available Popularity Metric")
    plt.xlabel(column)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "02_top_songs.png", dpi=200)
    plt.close()

    save_interpretation(
        "top_songs",
        "The ranking is based only on the available numerical popularity "
        "field. It is not generated when the field is absent."
    )


def plot_popularity_distribution(df):
    columns = [
        c for c in [
            "artist_popularity",
            "youtube_views",
            "youtube_likes",
            "chart_position",
        ]
        if c in df.columns and df[c].notna().sum() > 0
    ]

    if not columns:
        return

    column = columns[0]

    plt.figure(figsize=(10, 6))
    sns.histplot(df[column].dropna(), kde=True)
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "03_popularity_distribution.png", dpi=200)
    plt.close()

    save_interpretation(
        "popularity_distribution",
        f"The distribution of {column} indicates how concentrated or "
        f"spread the available popularity observations are."
    )


def plot_songs_by_year(df):
    if "release_year" not in df.columns:
        return

    counts = df["release_year"].dropna().astype(int).value_counts().sort_index()

    plt.figure(figsize=(11, 6))
    counts.plot(kind="line", marker="o")
    plt.title("Songs Released per Year")
    plt.xlabel("Release year")
    plt.ylabel("Number of songs")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "04_songs_per_year.png", dpi=200)
    plt.close()

    save_interpretation(
        "songs_per_year",
        "This chart describes how the number of collected songs varies "
        "across release years."
    )


def plot_average_popularity_by_year(df):
    if not {"release_year", "artist_popularity"}.issubset(df.columns):
        return

    data = df.dropna(
        subset=["release_year", "artist_popularity"]
    )

    if data.empty:
        return

    grouped = data.groupby("release_year")["artist_popularity"].mean()

    plt.figure(figsize=(11, 6))
    grouped.plot(marker="o")
    plt.title("Average Popularity by Release Year")
    plt.xlabel("Release year")
    plt.ylabel("Average popularity")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "05_average_popularity_year.png", dpi=200)
    plt.close()

    save_interpretation(
        "average_popularity_year",
        "The line represents the average available popularity score "
        "for each release year."
    )


def plot_chart_vs_popularity(df):
    if not {"chart_position", "artist_popularity"}.issubset(df.columns):
        return

    data = df.dropna(
        subset=["chart_position", "artist_popularity"]
    )

    if data.empty:
        return

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=data,
        x="chart_position",
        y="artist_popularity"
    )
    plt.title("Chart Position vs Popularity")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "06_chart_vs_popularity.png", dpi=200)
    plt.close()

    save_interpretation(
        "chart_vs_popularity",
        "The scatter plot helps examine whether chart position and the "
        "available popularity score move together."
    )


def plot_duration_vs_popularity(df):
    if not {"duration_seconds", "artist_popularity"}.issubset(df.columns):
        return

    data = df.dropna(
        subset=["duration_seconds", "artist_popularity"]
    )

    if data.empty:
        return

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=data,
        x="duration_seconds",
        y="artist_popularity"
    )
    plt.title("Song Duration vs Popularity")
    plt.xlabel("Duration (seconds)")
    plt.ylabel("Popularity")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "07_duration_vs_popularity.png", dpi=200)
    plt.close()

    save_interpretation(
        "duration_vs_popularity",
        "The chart explores whether song duration is associated with "
        "the available popularity measure."
    )


def plot_album_type(df):
    if not {"album_type", "artist_popularity"}.issubset(df.columns):
        return

    data = df.dropna(
        subset=["album_type", "artist_popularity"]
    )

    if data.empty:
        return

    plt.figure(figsize=(10, 6))
    sns.boxplot(
        data=data,
        x="album_type",
        y="artist_popularity"
    )
    plt.title("Album Type vs Popularity")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "08_album_type_vs_popularity.png", dpi=200)
    plt.close()

    save_interpretation(
        "album_type_vs_popularity",
        "The boxplot compares the distribution of popularity across "
        "available release types."
    )


def plot_genre(df):
    if not {"genre", "artist_popularity"}.issubset(df.columns):
        return

    data = df.dropna(
        subset=["genre", "artist_popularity"]
    ).copy()

    if data.empty:
        return

    data["genre"] = data["genre"].fillna("Unknown")
    top_genres = data["genre"].value_counts().head(10).index
    data = data[data["genre"].isin(top_genres)]

    if data.empty:
        return

    plt.figure(figsize=(11, 6))
    sns.boxplot(
        data=data,
        x="genre",
        y="artist_popularity"
    )
    plt.title("Genre vs Popularity")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "09_genre_vs_popularity.png", dpi=200)
    plt.close()

    save_interpretation(
        "genre_vs_popularity",
        "The chart compares available popularity distributions for "
        "the most frequently represented genres."
    )


def plot_correlation(df):
    numeric = df.select_dtypes(include="number")

    if numeric.shape[1] < 2:
        return

    plt.figure(figsize=(12, 9))
    sns.heatmap(
        numeric.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "10_correlation_heatmap.png", dpi=200)
    plt.close()

    save_interpretation(
        "correlation_heatmap",
        "The heatmap shows pairwise linear correlations among numerical "
        "variables. Correlation does not establish causation."
    )


def run_eda():
    df = pd.read_csv(CLEAN_CSV_PATH)

    plot_top_artists(df)
    plot_top_songs(df)
    plot_popularity_distribution(df)
    plot_songs_by_year(df)
    plot_average_popularity_by_year(df)
    plot_chart_vs_popularity(df)
    plot_duration_vs_popularity(df)
    plot_album_type(df)
    plot_genre(df)
    plot_correlation(df)

    return df


if __name__ == "__main__":
    run_eda()
