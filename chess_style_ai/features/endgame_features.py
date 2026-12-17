"""Group F: endgame characteristics.

Purpose: does the player steer into endgames, which kind, and how do they play
them (king activity, passed pawns, trading). Result/conversion are NOT here: they
measure strength, not style, and stay as metadata.
"""

import chess

from chess_style_ai.features import board_metrics as bm
from chess_style_ai.features.common import exchanges, mean, ratio

# Type when the endgame STARTS. It can never start as a pure pawn ending (material
# drops gradually), so pawn endings are measured separately by eg_pawn_ending.
TYPES = ["rook", "minor", "queen", "mixed"]


def features(ctx):
    rows, own = ctx.rows, ctx.own_plies
    start = next((i for i, r in enumerate(rows) if r["phase"] == "endgame"), None)
    out = {"reached_endgame": int(start is not None)}
    if start is None:
        out.update(
            {
                "endgame_start_frac": None,
                **{f"eg_{t}": 0 for t in TYPES},
                "eg_queenless": 0,
                "eg_pawn_ending": 0,
                "eg_king_centrality_avg": None,
                "eg_passed_avg": None,
                "eg_exchange_rate": None,
            }
        )
        return out

    board = own[start].board
    kind = bm.endgame_type(board)
    eg_rows = [r for r in rows if r["phase"] == "endgame"]
    eg_plies = {p.index for p, r in zip(own, rows, strict=False) if r["phase"] == "endgame"}
    eg_init = sum(1 for e in exchanges(ctx.plies) if e["initiator"] == ctx.color and e["start"] in eg_plies)
    out.update(
        {
            "endgame_start_frac": rows[start]["move_number"] / ctx.n,
            **{f"eg_{t}": int(kind == t) for t in TYPES},
            "eg_queenless": int(
                not board.pieces(chess.QUEEN, chess.WHITE) and not board.pieces(chess.QUEEN, chess.BLACK)
            ),
            "eg_pawn_ending": int(
                any(
                    bm.endgame_type(p.board) == "pawn"
                    for p, r in zip(own, rows, strict=False)
                    if r["phase"] == "endgame"
                )
            ),
            "eg_king_centrality_avg": mean(r["king_centrality"] for r in eg_rows),
            "eg_passed_avg": mean(r["own_passed"] for r in eg_rows),
            "eg_exchange_rate": ratio(eg_init, len(eg_rows)),
        }
    )
    return out
