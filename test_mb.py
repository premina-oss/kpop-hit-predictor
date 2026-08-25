import time
import requests

session = requests.Session()
session.headers.update({
    "User-Agent": "KpopHitPredictor/1.0 (university-data-mining-project; contact: your-email@example.com)",
    "Accept": "application/json",
})

params = {
    "query": 'artist:"BTS"',
    "fmt": "json",
    "limit": 5,
    "offset": 0,
}

for i in range(5):
    try:
        response = session.get("https://musicbrainz.org/ws/2/artist", params=params, timeout=30)
        print(i, response.status_code, response.text[:120])
    except Exception as exc:
        print(i, "FAILED:", type(exc).__name__, exc)
    time.sleep(1.5)
