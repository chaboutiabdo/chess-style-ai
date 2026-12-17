"""Download every public chess.com game of the given players as PGN.

Purpose: data collection (phase 1). Uses the public chess.com API, no login.
Saves config.DATASET_DIR/<user>.pgn. Run via: python -m chess_style_ai.main download user1 user2
Also: game_pgn(link) fetches ONE game from its chess.com link (used by the website).
"""

import http.client
import json
import re
import time
import urllib.error
import urllib.request

from chess_style_ai import config

HEADERS = {"User-Agent": "pgn-downloader/1.0"}
BROWSER = {"User-Agent": "Mozilla/5.0"}  # the game web page refuses unknown clients

# https://www.chess.com/game/live/188533526754, .../game/<uuid>, .../analysis/game/live/<id>?tab=...
GAME_LINK_RE = re.compile(
    r"^https?://(?:www\.)?chess\.com/(?:[\w/]*/)?"
    r"(\d+|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})/?(?:[?#].*)?$"
)
TITLE_RE = re.compile(r'og:title" content="Chess: ([\w-]+) vs ([\w-]+)"')


def get(url, headers=HEADERS):
    """GET with retries on rate limits (429) and dropped connections."""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code != 429:  # only retry rate limits
                raise
        except (OSError, http.client.HTTPException):  # dropped connection
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"gave up after retries: {url}")


def download(user, out_dir=config.DATASET_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        archives = json.loads(get(f"https://api.chess.com/pub/player/{user.lower()}/games/archives"))[
            "archives"
        ]
    except urllib.error.HTTPError as e:
        print(f"{user}: not found ({e.code})")
        return
    pgns = [get(a + "/pgn").strip() for a in archives]
    text = "\n\n".join(p for p in pgns if p) + "\n"
    (out_dir / f"{user}.pgn").write_text(text, encoding="utf-8")
    print(f"{user}: {text.count('[Event ')} games, {len(archives)} months")


def game_pgn(link):
    """PGN (with clocks) of one game from its chess.com link.

    The public API has no "game by id" call, so: the game's web page names the
    two players, then their monthly archives (newest first) are searched for the id.
    Only the id is taken from the link; every URL fetched is built here.
    """
    m = GAME_LINK_RE.match(link.strip())
    if not m:
        raise ValueError("not a chess.com game link (expected https://www.chess.com/game/live/...)")
    gid = m.group(1).lower()
    try:
        names = TITLE_RE.search(get(f"https://www.chess.com/game/live/{gid}", BROWSER))
    except urllib.error.HTTPError as e:
        raise LookupError(f"chess.com has no game {gid} ({e.code})") from e
    if not names:
        raise LookupError("could not read the player names from the game page")
    for user in names.groups():
        try:
            archives = json.loads(get(f"https://api.chess.com/pub/player/{user.lower()}/games/archives"))
        except urllib.error.HTTPError:
            continue  # closed account: try the opponent
        for month in reversed(archives["archives"]):
            for g in json.loads(get(month))["games"]:
                if g.get("uuid") == gid or g["url"].rstrip("/").endswith("/" + gid):
                    return g["pgn"]
    raise LookupError("game not found in either player's public archive")
