"""All paths and tunable constants in one place."""

from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "chess-games"  # <player>.pgn files or <player>/*.pgn folders
OUTPUT_DIR = ROOT / "output"

NA = "NA"  # how missing values are written to CSV

# --- cleaning -------------------------------------------------------------
MIN_MOVES = 5  # drop games where the tracked player made fewer moves
KEPT_TIME_CLASSES = {"bullet", "blitz", "rapid"}
FAST_MOVE_S = 1.0  # "fast move" threshold for fast_moves_pct

# --- split ----------------------------------------------------------------
TEST_FRACTION = 0.2  # latest 20% of each player's games -> test
N_FOLDS = 5  # hash folds for group-aware CV inside train

# --- chess heuristics -----------------------------------------------------
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
ENDGAME_MATERIAL = 13  # endgame = both sides' non-pawn material <= this
OPENING_FULLMOVES = 10  # phase "opening" = first 10 full moves (if not endgame)
SNAPSHOT_MOVE = 20  # knights/bishops left are measured before player's move 20
PREV_PLIES = 4  # plies of history stored per position row

# --- prepare (model-ready files) -----------------------------------------
MAX_PER_PLAYER = 5000  # train cap per player
TOP_CATEGORIES = 50  # one-hot vocabulary size for categorical features
