import json

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from src.config import CLEAN_CSV_PATH, REPORT_DIR


def explode_genres(df):
    data = df.copy()

    if "genre" not in data.columns:
        return data

    data["genre"] = (
        data["genre"]
        .fillna("Unknown")
        .astype(str)
        .str.split(",")
    )

    data = data.explode("genre")
    data["genre"] = data["genre"].str.strip()

    return data


def add_bins(df):
    data = df.copy()

    if "release_month" in data.columns:
        data["release_period"] = data["release_month"].apply(
            lambda x:
            "Q1" if x in [1, 2, 3]
            else "Q2" if x in [4, 5, 6]
            else "Q3" if x in [7, 8, 9]
            else "Q4" if x in [10, 11, 12]
            else "Unknown"
        )

    if "chart_position" in data.columns:
        data["chart_category"] = pd.cut(
            data["chart_position"],
            bins=[-float("inf"), 10, 50, float("inf")],
            labels=["TOP_10", "TOP_50", "OTHER"]
        ).astype(str)

    return data


def run_association_rules():
    df = pd.read_csv(CLEAN_CSV_PATH)
    df = add_bins(df)

    if "popularity_category" not in df.columns:
        raise ValueError(
            "Popularity category is required for association rules."
        )

    required = [
        "genre",
        "album_type",
        "popularity_category",
    ]

    for col in required:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str)

    df["genre"] = df["genre"].str.split(",")
    df = df.explode("genre")
    df["genre"] = df["genre"].str.strip()

    transactions = []

    for _, row in df.iterrows():
        items = {
            f"genre={row['genre']}",
            f"album_type={row['album_type']}",
            f"popularity={row['popularity_category']}",
        }

        if "release_period" in row:
            items.add(
                f"release_period={row['release_period']}"
            )

        if "chart_category" in row and row["chart_category"] != "nan":
            items.add(
                f"chart={row['chart_category']}"
            )

        transactions.append(items)

    all_items = sorted(
        set().union(*transactions)
    )

    encoded = pd.DataFrame(
        False,
        index=range(len(transactions)),
        columns=all_items
    )

    for i, transaction in enumerate(transactions):
        for item in transaction:
            encoded.loc[i, item] = True

    if len(encoded) < 5:
        raise ValueError(
            "Not enough observations for association-rule mining."
        )

    frequent = apriori(
        encoded,
        min_support=0.10,
        use_colnames=True
    )

    if frequent.empty:
        raise ValueError(
            "No frequent itemsets were found. "
            "Try lowering min_support."
        )

    rules = association_rules(
        frequent,
        metric="confidence",
        min_threshold=0.50
    )

    if not rules.empty:
        rules = rules.sort_values(
            ["lift", "confidence"],
            ascending=False
        )

    frequent.to_csv(
        REPORT_DIR / "frequent_itemsets.csv",
        index=False
    )

    rules.to_csv(
        REPORT_DIR / "association_rules.csv",
        index=False
    )

    summary = {
        "number_of_frequent_itemsets": int(len(frequent)),
        "number_of_rules": int(len(rules)),
        "minimum_support": 0.05,
        "minimum_confidence": 0.30,
    }

    with open(
        REPORT_DIR / "association_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    return frequent, rules


if __name__ == "__main__":
    frequent, rules = run_association_rules()
    print(rules.head(20))
