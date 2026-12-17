"""Group A: basic playing characteristics + clock (time-use) features.

Purpose: how often each piece type moves, how often the player captures,
checks, castles and promotes, and how they spend their clock. All rates are
per player move so games of different length are comparable.
"""

import statistics

import chess

from chess_style_ai import config
from chess_style_ai.features.common import mean, ratio

PIECES = {"P": "pawn", "N": "knight", "B": "bishop", "R": "rook", "Q": "queen", "K": "king"}


def features(ctx):
    rows, n = ctx.rows, ctx.n
    out = {"color_white": int(ctx.color == chess.WHITE), "n_moves": n}
    for letter, name in PIECES.items():
        out[f"{name}_move_pct"] = ratio(sum(r["moved_piece"] == letter for r in rows), n)
    captures = sum(r["is_capture"] for r in rows)
    checks = sum(r["is_check"] for r in rows)
    out["capture_rate"] = ratio(captures, n)
    out["check_rate"] = ratio(checks, n)
    out["promotion_rate"] = ratio(sum(r["is_promotion"] for r in rows), n)
    castle = next((r for r in rows if r["castle"]), None)
    out["castle_kingside"] = int(castle is not None and castle["castle"] == "K")
    out["castle_queenside"] = int(castle is not None and castle["castle"] == "Q")
    out["castle_move_frac"] = castle["move_number"] / n if castle else 0.0
    # META counts (kept in the CSV, not model inputs)
    out["total_captures"] = captures
    out["total_checks"] = checks
    out.update(clock_features(ctx))
    return out


def clock_features(ctx):
    """think_frac_avg  = mean(think) / (base + 40*inc)
    pct_time_used   = sum(think) / (base + inc * n_valid)
    fast_moves_pct  = share of think < FAST_MOVE_S
    think_cv        = pstdev(think) / mean(think)  (needs >= 2 values)
    Only valid think values are used (first move and missing clocks are None)."""
    valid = [r["think_s"] for r in ctx.rows if r["think_s"] is not None]
    avg = mean(valid)
    est = (ctx.base + 40 * ctx.inc) if ctx.base is not None else 0
    budget = (ctx.base + ctx.inc * len(valid)) if ctx.base is not None else 0
    return {
        "think_frac_avg": ratio(avg, est) if avg is not None else None,
        "pct_time_used": ratio(sum(valid), budget) if valid else None,
        "fast_moves_pct": ratio(sum(t < config.FAST_MOVE_S for t in valid), len(valid)),
        "think_cv": (statistics.pstdev(valid) / avg) if len(valid) >= 2 and avg else None,
        "avg_think_s": avg,  # META
        "n_clock_valid": len(valid),  # META
    }
