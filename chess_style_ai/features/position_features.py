"""Dataset 2: one row per decision of ONE side (position before the move -> move -> after).

Purpose: lets us study conditional behaviour ("does she keep the bishop when the
center is closed?"), and is the base the game-level aggregates are computed from,
so the two datasets can never disagree.

Columns are documented in docs/FEATURES.md. Values are raw Python values
(None = missing); dataset_builder formats them for CSV.
"""

import chess

from chess_style_ai import config
from chess_style_ai.features import board_metrics as bm

ID_COLUMNS = ["game_id", "player", "color", "split"]
COLUMNS = ID_COLUMNS + [
    "ply",
    "move_number",
    "fen_before",
    "prev_moves_uci",
    "move_uci",
    "move_san",
    "moved_piece",
    "captured_piece",
    "is_capture",
    "is_check",
    "is_recapture",
    "castle",
    "is_promotion",
    "think_s",
    # before the move
    "phase",
    "material_balance",
    "center_state",
    "tension",
    "own_center_pawns",
    "own_isolated",
    "own_doubled",
    "own_passed",
    "own_connected_passed",
    "own_backward",
    "own_islands",
    "own_chain_links",
    "own_advancement",
    "opp_isolated",
    "opp_doubled",
    "opp_passed",
    "opp_islands",
    "bishop_pair_own",
    "bishop_pair_opp",
    "knight_outposts",
    "bishop_mobility",
    "king_centrality",
    "n_legal",
    "n_legal_captures",
    "n_even_captures",
    "n_equal_captures",
    "can_recapture",
    # after the move
    "material_balance_after",
    "center_state_after",
    "tension_after",
    "own_isolated_after",
    "own_doubled_after",
    "own_passed_after",
    "own_islands_after",
    "opens_center",
    "locks_center",
    "is_pawn_break",
]


def _letter(piece_type):
    return chess.piece_symbol(piece_type).upper() if piece_type else ""


def rows(plies, color):
    """One dict per ply made by `color` (ids game_id/player/split are filled in later)."""
    out = []
    for ply in plies:
        if ply.color != color:
            continue
        before, after = ply.board, ply.after
        prev = plies[ply.index - 1] if ply.index else None
        recapture_sq = prev.move.to_square if prev is not None and prev.captured is not None else None
        n_legal, n_cap, n_even, n_equal, can_recap = bm.capture_options(before, recapture_sq)
        own, opp = bm.pawn_structure(before, color), bm.pawn_structure(before, not color)
        own_after = bm.pawn_structure(after, color)
        is_pawn_move = ply.piece == chess.PAWN
        out.append(
            {
                "color": "white" if color == chess.WHITE else "black",
                "ply": ply.index,
                "move_number": len(out) + 1,
                "fen_before": before.fen(),
                "prev_moves_uci": " ".join(
                    p.move.uci() for p in plies[max(0, ply.index - config.PREV_PLIES) : ply.index]
                ),
                "move_uci": ply.move.uci(),
                "move_san": ply.san,
                "moved_piece": _letter(ply.piece),
                "captured_piece": _letter(ply.captured),
                "is_capture": int(ply.captured is not None),
                "is_check": int(ply.is_check),
                "is_recapture": int(ply.is_recapture),
                "castle": ply.is_castle,
                "is_promotion": int(ply.move.promotion is not None),
                "think_s": ply.think,
                "phase": bm.phase(before),
                "material_balance": bm.material_balance(before, color),
                "center_state": bm.center_state(before),
                "tension": bm.tension_pairs(before),
                "own_center_pawns": bm.center_pawns(before, color),
                "own_isolated": own["isolated"],
                "own_doubled": own["doubled"],
                "own_passed": own["passed"],
                "own_connected_passed": own["connected_passed"],
                "own_backward": own["backward"],
                "own_islands": own["islands"],
                "own_chain_links": own["chain_links"],
                "own_advancement": own["advancement"],
                "opp_isolated": opp["isolated"],
                "opp_doubled": opp["doubled"],
                "opp_passed": opp["passed"],
                "opp_islands": opp["islands"],
                "bishop_pair_own": int(bm.has_bishop_pair(before, color)),
                "bishop_pair_opp": int(bm.has_bishop_pair(before, not color)),
                "knight_outposts": bm.knight_outposts(before, color),
                "bishop_mobility": bm.bishop_mobility(before, color),
                "king_centrality": bm.king_centrality(before, color),
                "n_legal": n_legal,
                "n_legal_captures": n_cap,
                "n_even_captures": n_even,
                "n_equal_captures": n_equal,
                "can_recapture": int(can_recap),
                "material_balance_after": bm.material_balance(after, color),
                "center_state_after": bm.center_state(after),
                "tension_after": bm.tension_pairs(after),
                "own_isolated_after": own_after["isolated"],
                "own_doubled_after": own_after["doubled"],
                "own_passed_after": own_after["passed"],
                "own_islands_after": own_after["islands"],
                "opens_center": int(
                    ply.captured is not None and bm.de_pawn_count(after) < bm.de_pawn_count(before)
                ),
                "locks_center": int(
                    is_pawn_move
                    and ply.captured is None
                    and bm.locked_center_pairs(after) > bm.locked_center_pairs(before)
                ),
                "is_pawn_break": int(
                    is_pawn_move and ply.captured is None and bm.is_pawn_break(after, ply.move, color)
                ),
            }
        )
    return out
