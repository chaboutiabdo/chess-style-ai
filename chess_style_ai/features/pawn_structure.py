"""Group D: pawn structure the player lives with, plus how often they play pawn breaks.

Purpose: averages of board_metrics.pawn_structure over the player's positions
(the board right before each of their moves), so a game-level number is exactly
the mean of the matching position-level column.
"""

from chess_style_ai.features.common import mean, ratio

AVERAGED = [
    "isolated",
    "doubled",
    "passed",
    "connected_passed",
    "backward",
    "islands",
    "chain_links",
    "advancement",
]


def features(ctx):
    rows = ctx.rows
    out = {f"{name}_avg": mean(r[f"own_{name}"] for r in rows) for name in AVERAGED}
    pawn_moves = sum(1 for r in rows if r["moved_piece"] == "P")
    out["pawn_break_rate"] = ratio(sum(r["is_pawn_break"] for r in rows), pawn_moves)
    return out
