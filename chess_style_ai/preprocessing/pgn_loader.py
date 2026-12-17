"""Load PGN files, split them into single games, parse, filter, and identify games.

Purpose: everything about turning raw PGN text into a trusted python-chess Game
for one tracked player. No feature calculation happens here.

Layouts supported (config.DATASET_DIR):
  <player>.pgn            one file per player (chess.com downloads)
  <player>/*.pgn          one folder per player (Lichess / manual collections)
"""

import hashlib
import io
import logging
import re
import uuid

import chess
import chess.pgn

from chess_style_ai import config

# Illegal moves are recorded in game.errors and counted as parse_error;
# the library's own log line per bad game would only flood the console.
logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)

LINK_RE = re.compile(r"/game/(?:live|daily)/([0-9a-fA-F-]{36})$")
# A new game starts where a blank line is followed by a header line "[...".
# (The movetext after the headers starts with "1." so it never matches.)
GAME_SPLIT_RE = re.compile(r"\n\s*\n(?=\[)")

# Order matters: "timeout vs insufficient" before "on time" / "insufficient material".
TERMINATIONS = [
    ("timeout vs insufficient", "timeout_vs_insufficient"),
    ("checkmate", "checkmate"),
    ("resignation", "resignation"),
    ("on time", "timeout"),
    ("abandoned", "abandoned"),
    ("repetition", "repetition"),
    ("insufficient material", "insufficient"),
    ("stalemate", "stalemate"),
    ("agreement", "agreement"),
    ("50-move", "fifty_move"),
]


# --- reading ----------------------------------------------------------------
def player_sources(dataset_dir=config.DATASET_DIR):
    """[(player, [pgn paths])] sorted by player name, for both supported layouts."""
    sources = {}
    for path in dataset_dir.glob("*.pgn"):
        sources.setdefault(path.stem, []).append(path)
    for folder in dataset_dir.iterdir():
        if folder.is_dir():
            sources.setdefault(folder.name, []).extend(sorted(folder.glob("*.pgn")))
    return sorted(sources.items(), key=lambda kv: kv[0].lower())


def split_games(text):
    """Split a PGN text into one raw text per game (blank chunks removed).
    Splitting first means one broken game can never stall the rest of a file."""
    return [g.strip() for g in GAME_SPLIT_RE.split(text) if g.strip()]


def parse(raw):
    """Raw game text -> python-chess Game, or None if it cannot be read at all."""
    try:
        return chess.pgn.read_game(io.StringIO(raw))
    except Exception:  # python-chess rarely raises; never let one game crash a run
        return None


# --- headers ------------------------------------------------------------------
def parse_time_control(tc):
    """'600' -> (600, 0.0, False); '180+2' -> (180, 2.0, False);
    '1/86400' -> (None, None, True); anything else -> (None, None, False)."""
    tc = (tc or "").strip()
    if re.fullmatch(r"1/\d+", tc):
        return None, None, True
    m = re.fullmatch(r"(\d+)(?:\+(\d+(?:\.\d+)?))?", tc)
    if not m:
        return None, None, False
    return int(m.group(1)), float(m.group(2) or 0), False


def time_class(headers):
    """bullet / blitz / rapid / daily / unknown.
    TimeClass header wins; else estimated game time = base + 40 * increment
    (< 180 s bullet, < 600 s blitz, otherwise rapid)."""
    if headers.get("TimeClass"):
        tcl = headers["TimeClass"].strip().lower()
        return tcl if tcl in config.KEPT_TIME_CLASSES | {"daily"} else "unknown"
    base, inc, is_daily = parse_time_control(headers.get("TimeControl"))
    if is_daily:
        return "daily"
    if base is None:
        return "unknown"
    est = base + 40 * inc
    return "bullet" if est < 180 else "blitz" if est < 600 else "rapid"


def game_id_and_fingerprint(headers, uci_moves):
    """(game_id, fingerprint).
    fingerprint = sha1(lower names | UTCDate | UTCTime | UCI moves), names never leak.
    game_id     = validated UUID from Link, else 'fp:<fingerprint>'."""
    raw = "|".join(
        [
            headers.get("White", "").lower(),
            headers.get("Black", "").lower(),
            headers.get("UTCDate", ""),
            headers.get("UTCTime", ""),
            uci_moves,
        ]
    )
    fingerprint = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]
    m = LINK_RE.search(headers.get("Link", "").strip())
    if m:
        try:
            return str(uuid.UUID(m.group(1))), fingerprint
        except ValueError:
            pass
    return "fp:" + fingerprint, fingerprint


def fold_of(game_id):
    """Fixed 0..N_FOLDS-1 bucket from game_id: both rows of a game share it."""
    return int(hashlib.sha1(game_id.encode("utf-8")).hexdigest(), 16) % config.N_FOLDS


def utc_datetime(headers):
    """'2021.04.28' + '03:10:48' -> '2021-04-28T03:10:48' (sortable), '' if missing."""
    d, t = headers.get("UTCDate", ""), headers.get("UTCTime", "")
    if not re.fullmatch(r"\d{4}\.\d{2}\.\d{2}", d):
        return ""
    return d.replace(".", "-") + ("T" + t if re.fullmatch(r"\d{2}:\d{2}:\d{2}", t) else "")


def player_result(result, color):
    """Result from the player's side: win / draw / loss / unknown."""
    if result == "1/2-1/2":
        return "draw"
    if result in ("1-0", "0-1"):
        return "win" if (result == "1-0") == (color == chess.WHITE) else "loss"
    return "unknown"


def termination_type(text):
    """'abwnwas won by checkmate' -> 'checkmate' (names dropped)."""
    text = (text or "").lower()
    for phrase, label in TERMINATIONS:
        if phrase in text:
            return label
    return "other"


def player_color(headers, player):
    """chess.WHITE / chess.BLACK if `player` is in the game (case-insensitive), else None."""
    name = player.lower()
    if headers.get("White", "").lower() == name:
        return chess.WHITE
    if headers.get("Black", "").lower() == name:
        return chess.BLACK
    return None


def filter_reason(game):
    """Why a parsed game is unusable, or None if it is a standard live game."""
    h = game.headers
    if "Variant" in h:
        return "variant"
    if "SetUp" in h or "FEN" in h:
        return "custom_fen"
    tcl = time_class(h)
    if tcl not in config.KEPT_TIME_CLASSES:
        return f"time_class_{tcl}"
    if game.errors:  # python-chess stores illegal / garbled moves here
        return "parse_error"
    if not any(True for _ in game.mainline_moves()):
        return "no_moves"
    return None
