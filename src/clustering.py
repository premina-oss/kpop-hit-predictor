import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CLEAN_CSV_PATH, FIGURE_DIR, REPORT_DIR, RANDOM_STATE


FEATURES = [
    "duration_seconds",
    "release_year",
    "release_month",
    "artist_experience",
    "artist_popularity",
    "chart_position",
]


def prepare_features(df):
    available = [c for c in FEATURES if c in df.columns]
    numeric = df[available].apply(pd.to_numeric, errors="coerce")

    # Drop columns with no usable values.
    numeric = numeric.dropna(axis=1, how="all")

    if numeric.shape[1] < 2:
        raise ValueError(
            "At least two usable numerical features are required for clustering."
        )

    numeric = numeric.fillna(numeric.median(numeric_only=True))
    numeric = numeric.fillna(0)

    return numeric


def run_clustering():
    df = pd.read_csv(CLEAN_CSV_PATH)
    X = prepare_features(df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    max_k = min(5, len(df) - 1)

    if max_k < 2:
        raise ValueError("Not enough records for clustering.")

    results = []

    for k in range(2, max_k + 1):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20
        )
        labels = model.fit_predict(X_scaled)

        score = silhouette_score(
            X_scaled,
            labels
        )

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": score,
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        REPORT_DIR / "clustering_scores.csv",
        index=False
    )

    best_k = int(
        result_df.loc[
            result_df["silhouette_score"].idxmax(),
            "k"
        ]
    )

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=20
    )

    df["cluster"] = final_model.fit_predict(X_scaled)

    cluster_stats = df.groupby("cluster")[X.columns].mean(
        numeric_only=True
    )

    cluster_stats.to_csv(
        REPORT_DIR / "cluster_statistics.csv"
    )

    plt.figure(figsize=(10, 6))
    plt.plot(
        result_df["k"],
        result_df["inertia"],
        marker="o"
    )
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.title("K-Means Elbow Method")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "11_kmeans_elbow.png",
        dpi=200
    )
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(
        result_df["k"],
        result_df["silhouette_score"],
        marker="o"
    )
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette score")
    plt.title("K-Means Silhouette Analysis")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "12_kmeans_silhouette.png",
        dpi=200
    )
    plt.close()

    # Use the first two standardized dimensions for visualization.
    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=df["cluster"],
        alpha=0.75
    )
    plt.xlabel(X.columns[0])
    plt.ylabel(X.columns[1])
    plt.title(f"K-Means Clusters (K={best_k})")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "13_kmeans_clusters.png",
        dpi=200
    )
    plt.close()

    df.to_csv(
        CLEAN_CSV_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        REPORT_DIR / "clustering_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            {
                "best_k": best_k,
                "features": list(X.columns),
            },
            f,
            indent=2
        )

    return df, result_df, cluster_stats


if __name__ == "__main__":
    df, scores, stats = run_clustering()
    print(scores)
    print(stats)
