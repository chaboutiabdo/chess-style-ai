"""Which column is what. The ONLY place that decides what may be a model input.

LABEL    player       -> the target. Never an input.
GROUP    game_id      -> grouping/splitting only. Never an input.
ID       fingerprint  -> duplicate detection. Never an input.
META     context and raw counts. Kept in the CSV, never default inputs.
SEQ      move/time sequences for later sequence models. Never tabular inputs.
FEATURE_GROUPS  model inputs, by group. DEFAULT_GROUPS excludes "opening" so the
                first model must learn style, not repertoire.
"""

from chess_style_ai.features import (
    basic_features,
    center_strategy,
    endgame_features,
    opening_features,
    pawn_structure,
    piece_preferences,
    trading_features,
)

# Every module exposes features(ctx) -> dict. Order = column order in the CSV.
MODULES = [
    basic_features,
    trading_features,
    piece_preferences,
    pawn_structure,
    center_strategy,
    endgame_features,
    opening_features,
]

LABEL = "player"
GROUP = "game_id"
ID = ["fingerprint"]
META = [
    "fold",
    "split",
    "utc_datetime",
    "opp_elo",
    "eco",
    "time_class",
    "base_s",
    "inc_s",
    "result",
    "termination",
    "total_captures",
    "total_checks",
    "avg_think_s",
    "n_clock_valid",
]
SEQ = ["moves", "player_moves_san", "player_moves_uci", "think_s"]

FEATURE_GROUPS = {
    "basic": [
        "color_white",
        "n_moves",
        "pawn_move_pct",
        "knight_move_pct",
        "bishop_move_pct",
        "rook_move_pct",
        "queen_move_pct",
        "king_move_pct",
        "capture_rate",
        "check_rate",
        "promotion_rate",
        "castle_kingside",
        "castle_queenside",
        "castle_move_frac",
    ],
    "clock": ["think_frac_avg", "pct_time_used", "fast_moves_pct", "think_cv"],
    "trading": [
        "exchange_init_rate",
        "even_exchange_share",
        "queen_exchange",
        "queen_exchange_init",
        "rook_exchanges",
        "minor_exchanges",
        "pawn_exchanges",
        "gave_N_got_B",
        "gave_B_got_N",
        "recapture_rate",
        "declined_even_capture_rate",
        "simplification_rate",
    ],
    "minor_pieces": [
        "knights_left_m20",
        "bishops_left_m20",
        "bishop_pair_m20",
        "outpost_pct",
        "bishop_mobility_avg",
        "gave_knight_share_closed",
        "gave_knight_share_open",
    ],
    "pawn_structure": [
        "isolated_avg",
        "doubled_avg",
        "passed_avg",
        "connected_passed_avg",
        "backward_avg",
        "islands_avg",
        "chain_links_avg",
        "advancement_avg",
        "pawn_break_rate",
    ],
    "center": [
        "center_pawns_avg",
        "pct_open",
        "pct_closed",
        "tension_resolve_rate",
        "center_open_per10",
        "center_lock_per10",
    ],
    "endgame": [
        "reached_endgame",
        "endgame_start_frac",
        "eg_rook",
        "eg_minor",
        "eg_queen",
        "eg_mixed",
        "eg_queenless",
        "eg_pawn_ending",
        "eg_king_centrality_avg",
        "eg_passed_avg",
        "eg_exchange_rate",
    ],
    "opening": ["first_move", "first4"],
}
DEFAULT_GROUPS = [g for g in FEATURE_GROUPS if g != "opening"]
CATEGORICAL = {"first_move", "first4"}

ALL_FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]
GAME_COLUMNS = [LABEL, GROUP] + ID + META + ALL_FEATURES + SEQ
NEVER_INPUTS = {LABEL, GROUP, *ID, *META, *SEQ}
assert not NEVER_INPUTS & set(ALL_FEATURES), "a non-input column is listed as a feature"
