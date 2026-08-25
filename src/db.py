import sqlite3
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


SCHEMA = '''
CREATE TABLE IF NOT EXISTS songs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_mbid TEXT UNIQUE,
    song_title TEXT,
    artist TEXT,
    artist_mbid TEXT,
    album TEXT,
    release_date TEXT,
    release_year INTEGER,
    release_month INTEGER,
    genre TEXT,
    duration_seconds REAL,
    album_type TEXT,
    artist_country TEXT,
    first_release_date TEXT,
    youtube_views REAL,
    youtube_likes REAL,
    chart_position REAL,
    artist_popularity REAL,
    member_count REAL,
    debut_year REAL,
    source TEXT DEFAULT 'MusicBrainz'
);

CREATE INDEX IF NOT EXISTS idx_artist ON songs(artist);
CREATE INDEX IF NOT EXISTS idx_release_year ON songs(release_year);
'''


def _sanitize_value(value: Any):
    """Convert a single DataFrame cell into something sqlite3 can bind.

    sqlite3 only accepts None, int, float, str, and bytes. Pandas can
    hand back several lookalikes that aren't any of those:
    - pd.NaT (missing datetime) and float('nan') (missing number) both
      need to become SQL NULL, i.e. Python None.
    - pd.Timestamp (a parsed datetime) needs to become a plain ISO
      string, since sqlite3 has no adapter for it.
    - numpy scalar types (np.int64, np.float64, etc.) look like
      numbers but aren't the built-in Python types sqlite3 expects on
      every platform/driver version, so they're cast down explicitly.
    """
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def get_connection(db_path: Path):
    return sqlite3.connect(db_path)


def initialize_database(db_path: Path):
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def insert_dataframe(df: pd.DataFrame, db_path: Path):
    initialize_database(db_path)

    columns = [
        "recording_mbid", "song_title", "artist", "artist_mbid",
        "album", "release_date", "release_year", "release_month",
        "genre", "duration_seconds", "album_type", "artist_country",
        "first_release_date", "youtube_views", "youtube_likes",
        "chart_position", "artist_popularity", "member_count",
        "debut_year", "source"
    ]

    data = df.copy()

    for column in columns:
        if column not in data.columns:
            data[column] = None

    data = data[columns]

    with get_connection(db_path) as conn:
        placeholders = ",".join(["?"] * len(columns))
        sql = f'''
            INSERT OR REPLACE INTO songs ({",".join(columns)})
            VALUES ({placeholders})
        '''
        for row in data.itertuples(index=False, name=None):
            sanitized_row = tuple(_sanitize_value(v) for v in row)
            conn.execute(sql, sanitized_row)
        conn.commit()


def load_database(db_path: Path) -> pd.DataFrame:
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM songs ORDER BY id",
            conn
        )