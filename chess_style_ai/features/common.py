"""Shared input object and tiny math helpers for the feature-group modules."""

from dataclasses import dataclass

import chess


@dataclass
class SideContext:
    """Everything a feature group may read about ONE side of ONE game."""

    plies: list  # all plies (walk.walk), both sides
    color: bool  # the side being described
    rows: list  # position_features.rows(plies, color), in move order
    base: float | None  # TimeControl base seconds
    inc: float | None  # TimeControl increment seconds

    @property
    def own_plies(self):
        return [p for p in self.plies if p.color == self.color]

    @property
    def n(self):
        return len(self.rows)


def mean(values):
    """Mean of the non-None values, None if there are none."""
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def ratio(num, den):
    """num / den, None when den is 0 (the behaviour had no opportunity to appear)."""
    return num / den if den else None


def exchanges(plies):
    """Capture-recapture pairs on the same square, non-overlapping, in game order.

    A pair is (ply i-1 captures on s, ply i immediately recaptures on s).
    In a longer sequence c1 c2 c3 c4 on one square the pairs are (c1,c2), (c3,c4);
    in c1 c2 c3 the third capture is a plain capture.
    Each pair: {start, initiator, first_taken, second_taken}
      first_taken  = piece the initiator captured
      second_taken = piece the initiator lost on the recapture
    """
    out, used = [], set()
    for ply in plies:
        if ply.is_recapture and (ply.index - 1) not in used:
            first = plies[ply.index - 1]
            out.append(
                {
                    "start": first.index,
                    "initiator": first.color,
                    "first_taken": first.captured,
                    "second_taken": ply.captured,
                }
            )
            used.update((first.index, ply.index))
    return out


def side_view(ex, color):
    """(gave, got, initiated) for `color` in exchange `ex`."""
    if ex["initiator"] == color:
        return ex["second_taken"], ex["first_taken"], True
    return ex["first_taken"], ex["second_taken"], False


MINOR = (chess.KNIGHT, chess.BISHOP)
