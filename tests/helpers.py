"""Shared test fixtures: build small PGN games and run feature extraction on them."""

import io
import uuid

import chess
import chess.pgn

from chess_style_ai.preprocessing.dataset_builder import extract_side

LINK = "https://www.chess.com/game/live/4636d720-a7cf-11eb-8f87-536974010001"

# First game of abwnwas.pgn (abwnwas = White, mates on move 9).
KNOWN_MOVES = (
    "1. e4 {[%clk 0:30:00]} 1... Nc6 {[%clk 0:30:00]} 2. Nh3 {[%clk 0:29:54.6]} "
    "2... Nf6 {[%clk 0:29:57.1]} 3. Ng5 {[%clk 0:29:52.8]} 3... h6 {[%clk 0:29:48.1]} "
    "4. Nf3 {[%clk 0:29:48.8]} 4... Nb4 {[%clk 0:29:37]} 5. c3 {[%clk 0:29:37]} "
    "5... Na6 {[%clk 0:29:24.3]} 6. Qb3 {[%clk 0:29:34.3]} 6... Nc5 {[%clk 0:29:16.8]} "
    "7. Qc4 {[%clk 0:29:20.1]} 7... b6 {[%clk 0:29:03.1]} 8. Ne5 {[%clk 0:29:16.6]} "
    "8... Rh7 {[%clk 0:28:36.5]} 9. Qxf7# {[%clk 0:29:14.3]}"
)


def pgn(moves=KNOWN_MOVES, result="1-0", white="abwnwas", black="weli55", **extra):
    """One PGN game as text. extra headers override defaults; value None removes a header."""
    headers = {
        "Event": "Live Chess",
        "Site": "Chess.com",
        "White": white,
        "Black": black,
        "Result": result,
        "UTCDate": "2021.04.28",
        "UTCTime": "03:10:48",
        "WhiteElo": "1204",
        "BlackElo": "799",
        "TimeControl": "1800",
        "ECO": "B00",
        "Termination": f"{white} won by checkmate",
        "Link": LINK,
    }
    headers.update(extra)
    head = "\n".join(f'[{k} "{v}"]' for k, v in headers.items() if v is not None)
    return f"{head}\n\n{moves} {result}\n\n"


def link(i):
    """A unique, valid chess.com link for game number i."""
    return f"https://www.chess.com/game/live/{uuid.UUID(int=i + 1)}"


def game(text):
    return chess.pgn.read_game(io.StringIO(text))


def side(moves, color=chess.WHITE, fen=None, **headers):
    """(features, position_rows) for one side of a game given as SAN movetext."""
    extra = dict(headers)
    if fen:
        extra.update(SetUp="1", FEN=fen)
    return extract_side(game(pgn(moves=moves, result="*", **extra)), color)
