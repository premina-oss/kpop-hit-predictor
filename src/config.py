from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"

MODEL_DIR = BASE_DIR / "models"

CSV_PATH = DATA_DIR / "kpop_songs.csv"
CLEAN_CSV_PATH = PROCESSED_DIR / "kpop_songs_cleaned.csv"
DB_PATH = DATA_DIR / "kpop_songs.sqlite3"

for directory in [
    DATA_DIR, RAW_DIR, PROCESSED_DIR,
    OUTPUT_DIR, FIGURE_DIR, REPORT_DIR, MODEL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

MUSICBRAINZ_URL = "https://musicbrainz.org/ws/2"
USER_AGENT = (
    "KpopHitPredictor/1.0 "
    "(university-data-mining-project; contact: your-email@example.com)"
)
REQUEST_DELAY = 1.1

# Last.fm supplies the popularity signal MusicBrainz doesn't have
# (listener count, play count). Free key: https://www.last.fm/api/account/create
# Read from an environment variable so no secret is hardcoded here.
import os as _os
LASTFM_URL = "https://ws.audioscrobbler.com/2.0/"
LASTFM_API_KEY = _os.environ.get("LASTFM_API_KEY", "")
LASTFM_REQUEST_DELAY = 0.25

DEFAULT_ARTISTS = [
    "BTS",
    "BLACKPINK",
    "TWICE",
    "SEVENTEEN",
    "EXO",
    "Red Velvet",
    "Stray Kids",
    "NewJeans",
    "IVE",
    "LE SSERAFIM",
    "aespa",
    "NCT 127",
    "NCT DREAM",
    "TXT",
    "ENHYPEN",
    "ATEEZ",
    "ITZY",
    "(G)I-DLE",
    "Girls' Generation",
    "SHINee",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20