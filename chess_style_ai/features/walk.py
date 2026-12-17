"""Replay a game ONCE and record every half-move (ply).

Purpose: every feature module reads this list instead of replaying the game
itself, so all features (game-level and position-level) see the same boards.
"""

from dataclasses import dataclass, field

import chess


@dataclass
class Ply:
    index: int  # 0-based ply number
    color: bool  # side that moved (chess.WHITE / chess.BLACK)
    move: chess.Move
    san: str
    board: chess.Board  # position BEFORE the move
    piece: int  # piece type moved
    captured: int | None  # piece type captured (en passant -> PAWN), else None
    is_check: bool
    is_castle: str  # "K", "Q" or ""
    is_recapture: bool  # captures on the square the opponent just captured on
    clock: float | None  # mover's clock after the move (%clk), None if missing
    think: float | None  # mover's think time, None if unknown (see below)
    after: chess.Board = field(default=None, repr=False)  # position AFTER the move


def walk(game, base, inc):
    """Return [Ply, ...] for the mainline of `game`.

    think = mover's previous clock + inc - clock (chess.com %clk is the time
    left after the move, increment already added). It is None when:
      - it is that side's FIRST move (chess.com sometimes does not run the
        clock on move 1, so that value is unreliable),
      - either clock is missing, or the time control is unknown,
      - the result is negative (lag-compensation noise).
    """
    board = game.board()
    plies = []
    last_clock = {chess.WHITE: None, chess.BLACK: None}
    moved_before = {chess.WHITE: False, chess.BLACK: False}

    for i, node in enumerate(game.mainline()):
        move, color = node.move, board.turn
        captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        castle = ""
        if board.is_castling(move):
            castle = "K" if board.is_kingside_castling(move) else "Q"
        prev = plies[-1] if plies else None
        recapture = (
            captured is not None
            and prev is not None
            and prev.captured is not None
            and prev.move.to_square == move.to_square
        )

        clock = node.clock()
        think = None
        if moved_before[color] and clock is not None and last_clock[color] is not None and inc is not None:
            think = last_clock[color] + inc - clock
            if think < 0:
                think = None
        last_clock[color] = clock
        moved_before[color] = True

        plies.append(
            Ply(
                index=i,
                color=color,
                move=move,
                san=board.san(move),
                board=board.copy(stack=False),
                piece=board.piece_type_at(move.from_square),
                captured=captured,
                is_check=board.gives_check(move),
                is_castle=castle,
                is_recapture=recapture,
                clock=clock,
                think=think,
            )
        )
        board.push(move)

    for i, ply in enumerate(plies):
        ply.after = plies[i + 1].board if i + 1 < len(plies) else board.copy(stack=False)
    return plies
