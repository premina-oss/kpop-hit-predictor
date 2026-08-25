# K-pop Hit Predictor

University-level Data Mining project:
**Discovering Patterns Behind Successful K-pop Songs Using Web Scraping and Data Mining**

## Features
- Public MusicBrainz data collection
- SQLite storage
- Data cleaning and preprocessing
- Exploratory Data Analysis
- K-Means clustering
- Apriori association-rule mining
- Decision Tree, Random Forest and Logistic Regression classification
- Linear Regression and Random Forest Regression
- Feature importance
- Joblib model persistence
- Streamlit dashboard

## Ethical collection
The scraper uses the public MusicBrainz API. It sends a descriptive User-Agent and enforces a delay of at least one second between API requests. Do not bypass CAPTCHAs, authentication, robots restrictions, or anti-bot protections.

Popularity metrics such as YouTube views/likes are optional. They are not fabricated when unavailable.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the full pipeline

```bash
python run_pipeline.py
```

For a small test collection:

```bash
python run_pipeline.py --artists "BTS,BLACKPINK,TWICE,SEVENTEEN" --max-recordings 100
```

Then:

```bash
streamlit run app.py
```

## Data source

MusicBrainz API:
https://musicbrainz.org/doc/MusicBrainz_API

The project does not claim that MusicBrainz popularity is a universal measure. Popularity categories are created from available numerical popularity/chart metrics. If those metrics are absent, the pipeline will not invent them.

## Project structure

```text
kpop_hit_predictor/
├── data/
│   ├── raw/
│   ├── processed/
│   └── kpop_songs.csv
├── notebooks/
├── src/
├── models/
├── outputs/
│   ├── figures/
│   └── reports/
├── app.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```
