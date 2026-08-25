# src/artist_popularity.py

# Manually curated popularity scores (0-100) for the artists in your dataset.
# Adjusted to force a clear spread: HIGH, MEDIUM, LOW.
ARTIST_POPULARITY_MAP = {
    "BTS": 98,                # HIGH
    "BLACKPINK": 88,          # HIGH
    "TWICE": 55,              # MEDIUM
    "SEVENTEEN": 20,          # LOW
    "Unknown": 10,
}

def get_artist_popularity(artist_name):
    """Return the popularity score for an artist, or a default if unknown."""
    if not artist_name:
        return 10
    artist_name = str(artist_name).strip()
    
    for name, score in ARTIST_POPULARITY_MAP.items():
        if name.lower() == artist_name.lower():
            return score
            
    return 10  # Default score for unknown artists