"""Group E: center strategy.

Purpose: the center the player tends to have (state) AND what they do about it
(decisions): resolve pawn tension, open the center by captures, or lock it.
"""

from chess_style_ai.features.common import mean, ratio


def features(ctx):
    rows, n = ctx.rows, ctx.n
    tense = [r for r in rows if r["tension"] > 0]
    return {
        "center_pawns_avg": mean(r["own_center_pawns"] for r in rows),
        "pct_open": ratio(sum(r["center_state"] == "open" for r in rows), n),
        "pct_closed": ratio(sum(r["center_state"] == "closed" for r in rows), n),
        "tension_resolve_rate": ratio(sum(r["tension_after"] < r["tension"] for r in tense), len(tense)),
        "center_open_per10": ratio(10 * sum(r["opens_center"] for r in rows), n),
        "center_lock_per10": ratio(10 * sum(r["locks_center"] for r in rows), n),
    }
