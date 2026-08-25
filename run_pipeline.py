import argparse

from src.scraper import collect_data
from src.preprocessing import process_data
from src.eda import run_eda
from src.clustering import run_clustering
from src.association_rules import run_association_rules
from src.classification import run_classification
from src.regression import run_regression
from src.config import DEFAULT_ARTISTS


def main():
    parser = argparse.ArgumentParser(
        description="Run the complete K-pop Hit Predictor pipeline."
    )

    parser.add_argument(
        "--artists",
        default=",".join(DEFAULT_ARTISTS),
        help="Comma-separated K-pop artist/group names."
    )

    parser.add_argument(
        "--max-recordings",
        type=int,
        default=200,
        help="Maximum recordings per artist."
    )

    args = parser.parse_args()

    artists = [
        x.strip()
        for x in args.artists.split(",")
        if x.strip()
    ]

    print("\n=== STEP 1: DATA COLLECTION ===")
    df = collect_data(
        artists,
        max_recordings_per_artist=args.max_recordings
    )

    if df.empty:
        raise RuntimeError(
            "No data was collected. Check network/API access and artist names."
        )

    print("\n=== STEP 2: PREPROCESSING + SQLITE ===")
    cleaned = process_data()

    print("\n=== STEP 3: EDA ===")
    run_eda()

    print("\n=== STEP 4: CLUSTERING ===")
    try:
        run_clustering()
    except ValueError as exc:
        print(f"Clustering skipped: {exc}")

    print("\n=== STEP 5: ASSOCIATION RULES ===")
    try:
        run_association_rules()
    except ValueError as exc:
        print(f"Association rules skipped: {exc}")

    print("\n=== STEP 6: CLASSIFICATION ===")
    try:
        run_classification()
    except ValueError as exc:
        print(f"Classification skipped: {exc}")

    print("\n=== STEP 7: REGRESSION ===")
    try:
        run_regression()
    except ValueError as exc:
        print(f"Regression skipped: {exc}")

    print("\nPipeline finished.")
    print(
        "Important: metrics requiring popularity/chart data "
        "are skipped rather than fabricated when the source does not provide them."
    )


if __name__ == "__main__":
    main()
