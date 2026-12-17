"""Pure functions that measure ONE board. No game history, no player labels.

Purpose: the single source of truth for chess-structure measurements. Both the
position-level rows and the game-level aggregates call these functions.
All definitions (and their limitations) are documented in docs/FEATURES.md.
"""

import chess

from chess_style_ai import config

V = config.PIECE_VALUES
CENTER_SQUARES = [chess.D4, chess.E4, chess.D5, chess.E5]
CENTER_FILES = (3, 4)  # d, e
TENSION_FILES = (2, 3, 4, 5)  # c, d, e, f
MINORS = (chess.KNIGHT, chess.BISHOP)


def _rel_rank(square, color):
    """Rank from the player's side: 0 = own back rank, 7 = opponent's back rank."""
    r = chess.square_rank(square)
    return r if color == chess.WHITE else 7 - r


def _ahead(rank_a, rank_b, color):
    """True if rank_a is in front of rank_b from `color`'s point of view."""
    return rank_a > rank_b if color == chess.WHITE else rank_a < rank_b


# --- material -------------------------------------------------------------------
def material(board, color):
    """Total piece value of `color` (king = 0)."""
    return sum(V[p] * len(board.pieces(p, color)) for p in V)


def non_pawn_material(board, color):
    return material(board, color) - len(board.pieces(chess.PAWN, color))


def material_balance(board, color):
    """Own material minus opponent material."""
    return material(board, color) - material(board, not color)


def has_bishop_pair(board, color):
    """Two or more bishops on different square colours."""
    bishops = board.pieces(chess.BISHOP, color)
    return bool(bishops & chess.BB_LIGHT_SQUARES) and bool(bishops & chess.BB_DARK_SQUARES)


# --- pawn structure ---------------------------------------------------------------
def pawn_structure(board, color):
    """Counts for `color`'s pawns:
    isolated        no own pawn on an adjacent file
    doubled         sum over files of (own pawns on file - 1)
    passed          no enemy pawn ahead on the same or an adjacent file
    connected_passed passed pawns with another own passed pawn on an adjacent file
    backward        not isolated, no own pawn on an adjacent file level with or
                    behind it, and its stop square is attacked by an enemy pawn
    islands         groups of adjacent files containing own pawns
    chain_links     own pawns defended by an own pawn
    advancement     mean relative rank of own pawns (1 = start), None if no pawns
    """
    own = board.pieces(chess.PAWN, color)
    enemy = board.pieces(chess.PAWN, not color)
    files = {}
    for sq in own:
        files.setdefault(chess.square_file(sq), []).append(chess.square_rank(sq))

    isolated = backward = chain = 0
    passed_squares = []
    for sq in own:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        neighbours = [nf for nf in (f - 1, f + 1) if nf in files]
        if not neighbours:
            isolated += 1
        if not any(
            chess.square_file(e) in (f - 1, f, f + 1) and _ahead(chess.square_rank(e), r, color)
            for e in enemy
        ):
            passed_squares.append(sq)
        if board.attackers(color, sq) & own:
            chain += 1
        stop_rank = r + 1 if color == chess.WHITE else r - 1
        if neighbours and 0 <= stop_rank <= 7:
            supported = any(not _ahead(nr, r, color) for nf in neighbours for nr in files[nf])
            stop = chess.square(f, stop_rank)
            if not supported and board.attackers(not color, stop) & enemy:
                backward += 1

    passed_files = [chess.square_file(s) for s in passed_squares]
    connected = sum(1 for f in passed_files if (f - 1) in passed_files or (f + 1) in passed_files)
    doubled = sum(len(rs) - 1 for rs in files.values())
    islands, prev = 0, None
    for f in sorted(files):
        if prev is None or f != prev + 1:
            islands += 1
        prev = f
    advancement = (sum(_rel_rank(s, color) for s in own) / len(own)) if own else None
    return {
        "isolated": isolated,
        "doubled": doubled,
        "passed": len(passed_squares),
        "connected_passed": connected,
        "backward": backward,
        "islands": islands,
        "chain_links": chain,
        "advancement": advancement,
    }


def is_pawn_break(board_after, move, color):
    """A non-capturing pawn move whose pawn now attacks, or is attacked by, an enemy pawn."""
    sq = move.to_square
    if board_after.piece_type_at(sq) != chess.PAWN:  # promotion
        return False
    enemy = board_after.pieces(chess.PAWN, not color)
    return bool(board_after.attacks(sq) & enemy) or bool(board_after.attackers(not color, sq) & enemy)


# --- center -----------------------------------------------------------------------
def center_pawns(board, color):
    """Own pawns on d4, e4, d5, e5."""
    return sum(1 for sq in CENTER_SQUARES if board.piece_at(sq) == chess.Piece(chess.PAWN, color))


def de_pawn_count(board):
    """Pawns of both colours on the d- and e-files."""
    mask = chess.BB_FILE_D | chess.BB_FILE_E
    return len(board.pieces(chess.PAWN, chess.WHITE) & mask) + len(
        board.pieces(chess.PAWN, chess.BLACK) & mask
    )


def locked_center_pairs(board):
    """d/e-file white pawns blocked head-on by a black pawn directly in front."""
    black_pawn = chess.Piece(chess.PAWN, chess.BLACK)
    return sum(
        1
        for sq in board.pieces(chess.PAWN, chess.WHITE)
        if chess.square_file(sq) in CENTER_FILES
        and chess.square_rank(sq) < 7
        and board.piece_at(sq + 8) == black_pawn
    )


def center_state(board):
    """'closed' if a d/e pawn pair is locked, 'open' if <= 1 pawn on d+e files, else 'semi'."""
    if locked_center_pairs(board):
        return "closed"
    if de_pawn_count(board) <= 1:
        return "open"
    return "semi"


def tension_pairs(board):
    """Pawn-attacks-pawn contacts with both pawns on files c-f (each pair counted once)."""
    white = board.pieces(chess.PAWN, chess.WHITE)
    black = board.pieces(chess.PAWN, chess.BLACK)
    n = 0
    for sq in white:
        if chess.square_file(sq) in TENSION_FILES:
            n += sum(1 for t in board.attacks(sq) & black if chess.square_file(t) in TENSION_FILES)
    return n


# --- pieces -------------------------------------------------------------------------
def knight_outposts(board, color):
    """Own knights on an outpost: in the opponent's half, defended by an own pawn,
    and no enemy pawn on an adjacent file that could ever advance to attack it."""
    own_pawns = board.pieces(chess.PAWN, color)
    enemy = board.pieces(chess.PAWN, not color)
    n = 0
    for sq in board.pieces(chess.KNIGHT, color):
        if _rel_rank(sq, color) < 4 or not (board.attackers(color, sq) & own_pawns):
            continue
        f, r = chess.square_file(sq), chess.square_rank(sq)
        # an enemy pawn can attack sq later only if it is still "behind" sq from its side
        if not any(
            chess.square_file(e) in (f - 1, f + 1) and _ahead(chess.square_rank(e), r, color) for e in enemy
        ):
            n += 1
    return n


def bishop_mobility(board, color):
    """Mean number of squares attacked per own bishop, None if no bishops."""
    bishops = board.pieces(chess.BISHOP, color)
    if not bishops:
        return None
    return sum(len(board.attacks(sq)) for sq in bishops) / len(bishops)


def king_centrality(board, color):
    """0 (corner) .. 3 (d4/e4/d5/e5) for `color`'s king."""
    sq = board.king(color)
    if sq is None:
        return None
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return 3 - (max(abs(f - 3.5), abs(r - 3.5)) - 0.5)


# --- phase ---------------------------------------------------------------------------
def is_endgame(board):
    """Both sides have non-pawn material <= ENDGAME_MATERIAL."""
    return all(non_pawn_material(board, c) <= config.ENDGAME_MATERIAL for c in chess.COLORS)


def endgame_type(board):
    """pawn / rook / minor / queen / mixed, from the non-king, non-pawn pieces on board."""
    kinds = {
        p
        for p in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        if board.pieces(p, chess.WHITE) or board.pieces(p, chess.BLACK)
    }
    if not kinds:
        return "pawn"
    if kinds == {chess.ROOK}:
        return "rook"
    if kinds <= set(MINORS):
        return "minor"
    if kinds == {chess.QUEEN}:
        return "queen"
    return "mixed"


def phase(board):
    """'endgame' (material rule), 'opening' (first OPENING_FULLMOVES moves), else 'middlegame'."""
    if is_endgame(board):
        return "endgame"
    return "opening" if board.fullmove_number <= config.OPENING_FULLMOVES else "middlegame"


# --- capture opportunities --------------------------------------------------------
def capture_options(board, recapture_square=None):
    """For the side to move: (n_legal, n_captures, n_even_or_better, n_equal, can_recapture).
    even_or_better: victim value >= attacker value; equal: victim value == attacker value
    (N and B count as equal). can_recapture: a legal capture lands on recapture_square."""
    n_legal = n_cap = n_even = n_equal = 0
    can_recapture = False
    for move in board.legal_moves:
        n_legal += 1
        if not board.is_capture(move):
            continue
        n_cap += 1
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        attacker = board.piece_type_at(move.from_square)
        if V[victim] >= V[attacker]:
            n_even += 1
        if V[victim] == V[attacker]:
            n_equal += 1
        if move.to_square == recapture_square:
            can_recapture = True
    return n_legal, n_cap, n_even, n_equal, can_recapture
