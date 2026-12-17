"""Group B: piece-trading preferences.

Purpose: separate real exchanges (capture answered by an immediate recapture on
the same square) from plain captures, and measure trading DECISIONS relative to
the opportunities the player actually had (spec section 9), not raw counts only.
"""

import chess

from chess_style_ai import config
from chess_style_ai.features.common import MINOR, exchanges, ratio, side_view

V = config.PIECE_VALUES


def features(ctx):
    color, rows = ctx.color, ctx.rows
    exs = [side_view(e, color) for e in exchanges(ctx.plies)]
    initiated = [(gave, got) for gave, got, init in exs if init]
    even_init = [1 for gave, got in initiated if V[gave] == V[got]]

    def both(kind_a, kinds_b=None):
        kinds_b = kinds_b or kind_a
        return sum(1 for gave, got, _ in exs if gave in kind_a and got in kinds_b)

    return {
        "exchange_init_rate": ratio(len(initiated), ctx.n),
        "even_exchange_share": ratio(len(even_init), len(initiated)),
        "queen_exchange": int(both((chess.QUEEN,)) > 0),
        "queen_exchange_init": int(any(g == chess.QUEEN and t == chess.QUEEN for g, t in initiated)),
        "rook_exchanges": both((chess.ROOK,)),
        "minor_exchanges": both(MINOR),
        "pawn_exchanges": both((chess.PAWN,)),
        "gave_N_got_B": both((chess.KNIGHT,), (chess.BISHOP,)),
        "gave_B_got_N": both((chess.BISHOP,), (chess.KNIGHT,)),
        # decisions under opportunity
        "recapture_rate": ratio(
            sum(r["is_recapture"] for r in rows if r["can_recapture"]), sum(r["can_recapture"] for r in rows)
        ),
        "declined_even_capture_rate": ratio(
            sum(1 for r in rows if r["n_even_captures"] and not r["is_capture"]),
            sum(1 for r in rows if r["n_even_captures"]),
        ),
        "simplification_rate": ratio(len(even_init), sum(1 for r in rows if r["n_equal_captures"])),
    }
