import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from src.config import (
    CSV_PATH,
    RAW_DIR,
    MUSICBRAINZ_URL,
    USER_AGENT,
    REQUEST_DELAY,
    DEFAULT_ARTISTS,
    LASTFM_URL,
    LASTFM_API_KEY,
    LASTFM_REQUEST_DELAY,
)

LOG_FILE = RAW_DIR / "scraper.log"
RAW_FILE = RAW_DIR / "musicbrainz_recordings.json"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

session = requests.Session()
session.headers.update({
    "User-Agent": USER_AGENT,
    "Accept": "application/json",
})


def request_json(endpoint: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    url = f"{MUSICBRAINZ_URL}/{endpoint.lstrip('/')}"

    # MusicBrainz's public API goes through brief overloaded/busy spells
    # (confirmed via manual testing: back-to-back 503s followed by clean
    # 200s within seconds). A short retry budget gives up mid-outage, so
    # this uses more attempts with a longer, capped backoff - enough
    # runway to ride out a busy period without hammering the server.
    max_retries = 8
    max_backoff_seconds = 60

    for attempt in range(1, max_retries + 1):

        try:
            print(f"\nRequesting: {url}")
            print(f"Parameters: {params}")
            print(f"Attempt: {attempt}/{max_retries}")

            response = session.get(
                url,
                params=params,
                timeout=30,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json",
                },
            )

            print(f"HTTP Status: {response.status_code}")

            # Successful request
            if response.status_code == 200:

                # Wait before the next API request.
                # MusicBrainz recommends no more than
                # one request per second.
                time.sleep(1.5)

                return response.json()

            # Rate limited / temporarily unavailable
            if response.status_code in (429, 503):

                print(
                    f"MusicBrainz temporarily unavailable "
                    f"(HTTP {response.status_code})."
                )

                wait_time = min(5 * attempt, max_backoff_seconds)

                print(
                    f"Waiting {wait_time} seconds before retry..."
                )

                time.sleep(wait_time)
                continue

            # Bad request / other HTTP error
            print("Server response:")
            print(response.text[:1000])

            response.raise_for_status()

        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
        ) as exc:

            print(
                f"Connection problem on attempt "
                f"{attempt}/{max_retries}: {exc}"
            )
            print(
                "(This is usually MusicBrainz dropping the connection "
                "during a busy/overloaded period rather than a real "
                "network fault - retrying.)"
            )

            if attempt < max_retries:

                wait_time = min(5 * attempt, max_backoff_seconds)

                print(
                    f"Waiting {wait_time} seconds "
                    f"before retry..."
                )

                time.sleep(wait_time)

            else:

                print(
                    "Maximum retries reached."
                )

        except requests.RequestException as exc:

            print(f"REQUEST ERROR: {exc}")

            logging.exception(
                "Request failed: %s | %s",
                exc,
                params
            )

            return None

        except ValueError as exc:

            print(
                f"Invalid JSON response: {exc}"
            )

            return None

    return None


def search_artist(name: str) -> Optional[Dict[str, Any]]:
    params = {
        "query": f'artist:"{name}"',
        "fmt": "json",
        "limit": 5,
        "offset": 0,
    }
    data = request_json("artist", params)
    if not data or not data.get("artists"):
        return None

    # Prefer an exact case-insensitive name match.
    artists = data["artists"]
    exact = [a for a in artists if a.get("name", "").lower() == name.lower()]
    return exact[0] if exact else artists[0]


def browse_recordings(
    artist_mbid: str,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:

    params = {
        "artist": artist_mbid,
        "fmt": "json",
        "limit": min(limit, 100),
        "offset": offset,
        "inc": "genres+artist-credits",
    }

    data = request_json(
        "recording",
        params
    )

    if not data:
        return []

    return data.get(
        "recordings",
        []
    )

def fetch_release_info(recording_mbid: str) -> Dict[str, Any]:
    """Look up a single recording by MBID to get its release/album info.

    This is a separate call from browse_recordings() because
    MusicBrainz's browse endpoint (GET /recording?artist=...) and its
    lookup endpoint (GET /recording/<mbid>) accept different sets of
    `inc` values - `releases` and `release-groups` are only valid on
    the lookup endpoint. Confirmed via a live 400 response: "releases
    is not a valid inc parameter for the recording resource" when
    attempted on browse.
    """
    if not recording_mbid:
        return {}

    params = {
        "fmt": "json",
        "inc": "releases+release-groups",
    }
    data = request_json(f"recording/{recording_mbid}", params)
    if not data:
        return {}
    return first_release(data)


def first_release(recording: Dict[str, Any]) -> Dict[str, Any]:
    releases = recording.get("releases") or []
    if not releases:
        return {}

    releases = sorted(
        releases,
        key=lambda x: x.get("date") or "9999-99-99"
    )
    return releases[0]


def extract_recording(
    artist: Dict[str, Any],
    recording: Dict[str, Any],
    release: Dict[str, Any] = None,
) -> Dict[str, Any]:

    release = release or {}
    genres = recording.get("genres") or []

    genre_names = [
        g.get("name")
        for g in genres
        if g.get("name")
    ]

    duration_ms = recording.get("length")

    duration_seconds = (
        float(duration_ms) / 1000
        if duration_ms is not None
        else None
    )

    release = release
    release_date_str = release.get("date")

    release_year = None
    release_month = None
    if release_date_str:
        date_parts = release_date_str.split("-")
        if len(date_parts) >= 1 and date_parts[0].isdigit():
            release_year = int(date_parts[0])
        if len(date_parts) >= 2 and date_parts[1].isdigit():
            release_month = int(date_parts[1])

    album_type = (
        (release.get("release-group") or {}).get("primary-type")
    )

    return {
        "recording_mbid": recording.get("id"),

        "song_title": recording.get("title"),

        "artist": artist.get("name"),

        "artist_mbid": artist.get("id"),

        "album": release.get("title"),

        "release_date": release_date_str,

        "release_year": release_year,

        "release_month": release_month,

        "genre": ", ".join(
            genre_names[:5]
        ) if genre_names else None,

        "duration_seconds": duration_seconds,

        "album_type": album_type,

        "artist_country": (
            (artist.get("area") or {}).get("name")
        ),

        "first_release_date": (
            recording.get("first-release-date")
        ),

        # These are intentionally empty because
        # MusicBrainz does not provide them here.
        "youtube_views": None,

        "youtube_likes": None,

        "chart_position": None,

        "artist_popularity": None,

        "member_count": None,

        "debut_year": (
            (artist.get("life-span") or {}).get("begin")
        ),

        "source": "MusicBrainz",
    }


def enrich_with_lastfm(record: Dict[str, Any]) -> Dict[str, Any]:
    """Add a real popularity signal (Last.fm listener count) to a record.

    MusicBrainz has no popularity data at all, which is why every
    popularity/chart field above was hardcoded to None. Last.fm's free
    API gives per-track listener/playcount, which we use as the
    continuous popularity metric that preprocessing.py's
    create_popularity_target() needs to build LOW/MEDIUM/HIGH labels.

    If no API key is configured, this is skipped entirely rather than
    inventing a number - the record keeps artist_popularity=None, and
    downstream steps correctly skip classification/regression until a
    real key is supplied.
    """
    if not LASTFM_API_KEY:
        return record

    if not record.get("song_title") or not record.get("artist"):
        return record

    params = {
        "method": "track.getInfo",
        "api_key": LASTFM_API_KEY,
        "artist": record["artist"],
        "track": record["song_title"],
        "format": "json",
    }

    try:
        response = session.get(LASTFM_URL, params=params, timeout=15)
        time.sleep(LASTFM_REQUEST_DELAY)

        if response.status_code != 200:
            return record

        data = response.json()
        track = data.get("track", {})
        listeners = track.get("listeners")
        playcount = track.get("playcount")

        if listeners is not None:
            record["artist_popularity"] = float(listeners)
        if playcount is not None:
            record["youtube_views"] = None  # explicitly not YouTube data
            record["lastfm_playcount"] = float(playcount)

    except (requests.RequestException, ValueError, KeyError) as exc:
        logging.warning(
            "Last.fm lookup failed for '%s' by %s: %s",
            record.get("song_title"), record.get("artist"), exc,
        )

    return record


def collect_artist(
    artist_name: str,
    max_recordings: int = 200,
) -> List[Dict[str, Any]]:
    artist = search_artist(artist_name)

    if not artist:
        logging.warning("Artist not found: %s", artist_name)
        return []

    artist_mbid = artist.get("id")
    all_records = []
    offset = 0
    page_size = 100

    while len(all_records) < max_recordings:
        remaining = max_recordings - len(all_records)
        current_limit = min(page_size, remaining)

        recordings = browse_recordings(
            artist_mbid,
            limit=current_limit,
            offset=offset,
        )

        if not recordings:
            break

        for recording in recordings:
            release = fetch_release_info(recording.get("id"))
            record = extract_recording(artist, recording, release)
            record = enrich_with_lastfm(record)
            all_records.append(
                record
            )

        offset += len(recordings)

        if len(recordings) < current_limit:
            break

    return all_records


def remove_duplicates(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    unique = {}
    for record in records:
        key = record.get("recording_mbid")
        if key:
            unique[key] = record
    return list(unique.values())


def save_raw(records: List[Dict[str, Any]]):
    with open(RAW_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def save_csv(records: List[Dict[str, Any]]):
    df = pd.DataFrame(records)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")


def collect_data(
    artists: List[str],
    max_recordings_per_artist: int = 200,
) -> pd.DataFrame:
    records = []

    for index, artist in enumerate(artists, start=1):
        logging.info(
            "Processing %d/%d: %s",
            index, len(artists), artist
        )
        print(f"[{index}/{len(artists)}] Collecting: {artist}")

        records.extend(
            collect_artist(
                artist,
                max_recordings=max_recordings_per_artist,
            )
        )

    records = remove_duplicates(records)
    save_raw(records)
    save_csv(records)

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artists",
        default=",".join(DEFAULT_ARTISTS),
        help="Comma-separated artist/group names.",
    )
    parser.add_argument(
        "--max-recordings",
        type=int,
        default=200,
        help="Maximum recordings per artist.",
    )

    args = parser.parse_args()

    artists = [
        name.strip()
        for name in args.artists.split(",")
        if name.strip()
    ]

    df = collect_data(
        artists,
        max_recordings_per_artist=args.max_recordings,
    )

    print(f"Collected {len(df)} unique song records.")
    print(f"Saved to {CSV_PATH}")


if __name__ == "__main__":
    main()