"""Group C: knight vs bishop preferences.

Purpose: does the player keep knights or bishops, use outposts, keep the bishop
pair, and - conditioned on the pawn structure at that moment - which minor piece
do they give up in exchanges?
"""

import chess

from chess_style_ai import config
from chess_style_ai.features import board_metrics as bm
from chess_style_ai.features.common import MINOR, exchanges, mean, ratio, side_view


def features(ctx):
    color = ctx.color
    own = ctx.own_plies
    snap = own[config.SNAPSHOT_MOVE - 1].board if len(own) >= config.SNAPSHOT_MOVE else None

    gave_by_state = {"closed": [], "open": []}
    for ex in exchanges(ctx.plies):
        gave, _, _ = side_view(ex, color)
        state = bm.center_state(ctx.plies[ex["start"]].board)
        if gave in MINOR and state in gave_by_state:
            gave_by_state[state].append(gave == chess.KNIGHT)

    return {
        "knights_left_m20": len(snap.pieces(chess.KNIGHT, color)) if snap else None,
        "bishops_left_m20": len(snap.pieces(chess.BISHOP, color)) if snap else None,
        "bishop_pair_m20": int(bm.has_bishop_pair(snap, color)) if snap else None,
        "outpost_pct": ratio(sum(r["knight_outposts"] > 0 for r in ctx.rows), ctx.n),
        "bishop_mobility_avg": mean(r["bishop_mobility"] for r in ctx.rows),
        "gave_knight_share_closed": ratio(sum(gave_by_state["closed"]), len(gave_by_state["closed"])),
        "gave_knight_share_open": ratio(sum(gave_by_state["open"]), len(gave_by_state["open"])),
    }
