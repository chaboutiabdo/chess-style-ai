"""Predict which known player played an unknown game (spec phases 8-10).

Each side of a game is scored SEPARATELY (the names in the PGN are never used),
so it works on anonymised PGNs too. Output per side: top-k players with
probabilities, plus the reasons: the game's unusual habits (compared with
other games of the same time control) that the predicted player shares.

  python -m chess_style_ai.main predict game.pgn [--side white|black|both] [--moves N]

--moves N analyses only the first N moves of each side (partial games, phase 9).
Reasons are statistical similarities, not proof of intent or identity.
"""

import io

import chess
import chess.pgn
import numpy as np

from chess_style_ai import config
from chess_style_ai.preprocessing import pgn_loader as L
from chess_style_ai.preprocessing.dataset_builder import extract_side
from chess_style_ai.training import prepare as P

MODEL_PATH = config.OUTPUT_DIR / "models" / "best_model.joblib"
SIDES = {"white": [chess.WHITE], "black": [chess.BLACK], "both": [chess.WHITE, chess.BLACK]}

# Plain-language names for the reasons shown to the user.
DESCRIPTIONS = {
    "fast_moves_pct": "share of moves played in under 1 second",
    "think_frac_avg": "average thinking time per move",
    "think_cv": "how uneven the thinking times are",
    "pct_time_used": "share of the clock used",
    "center_pawns_avg": "pawns on the central squares",
    "chain_links_avg": "pawns protected by other pawns (pawn chains)",
    "advancement_avg": "how far the pawns are pushed",
    "pawn_break_rate": "pawn breaks (pawn moves that hit enemy pawns)",
    "castle_move_frac": "how late castling happens",
    "bishop_mobility_avg": "bishop activity (squares attacked)",
    "pct_closed": "time spent with a closed center",
    "pct_open": "time spent with an open center",
    "declined_even_capture_rate": "declining equal-or-better captures",
    "check_rate": "checks given",
    "capture_rate": "captures made",
    "king_move_pct": "king moves",
    "queen_move_pct": "queen moves",
    "knight_move_pct": "knight moves",
    "bishop_move_pct": "bishop moves",
    "rook_move_pct": "rook moves",
    "pawn_move_pct": "pawn moves",
    "exchange_init_rate": "exchanges started",
    "recapture_rate": "recapturing when possible",
    "tension_resolve_rate": "resolving central pawn tension quickly",
    "center_open_per10": "captures that open the center",
    "center_lock_per10": "pawn moves that lock the center",
    "outpost_pct": "knights on outposts",
    "isolated_avg": "isolated pawns",
    "doubled_avg": "doubled pawns",
    "passed_avg": "passed pawns",
    "n_moves": "game length",
    "gave_N_got_B": "giving a knight for a bishop",
    "gave_B_got_N": "giving a bishop for a knight",
    "knights_left_m20": "knights kept until move 20",
    "bishops_left_m20": "bishops kept until move 20",
    "eg_minor": "reaching minor-piece endgames",
    "eg_rook": "reaching rook endgames",
    "eg_queen": "reaching queen endgames",
    "eg_pawn_ending": "reaching pure pawn endings",
    "reached_endgame": "reaching an endgame",
    "queen_exchange": "trading queens",
}


def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m chess_style_ai.main train` first")
    import joblib  # imported here so the browser version (no joblib) can use this module

    return joblib.load(path)


def truncate(game, n_moves):
    """A copy of `game` keeping only the first n_moves moves of each side (2*n plies)."""
    copy = chess.pgn.read_game(io.StringIO(str(game)))
    if n_moves is None:
        return copy
    node = copy
    for _ in range(2 * n_moves):
        if not node.variations:
            return copy
        node = node.variations[0]
    node.variations = []
    return copy


def encode_side(game, color, meta):
    """(raw features, encoded vector) for one side, exactly as in training."""
    feats, _ = extract_side(game, color)
    row = {**feats, "time_class": L.time_class(game.headers)}
    return feats, np.array(P.encode(row, meta["columns"], meta), dtype=float)


def explain(x, feats, player, bundle, n=4):
    """The game's habits that are unusual for its time control AND typical of `player`.
    x and the player profile are both z-scores within the time class, so x*profile > 0
    means "the game and the player deviate from the average in the same direction"."""
    profile = bundle["profiles"][player]
    out = []
    for i, name in enumerate(bundle["features"]):
        if "=" in name or abs(x[i]) < 0.5 or abs(profile[i]) < 0.25 or x[i] * profile[i] <= 0:
            continue
        weight = x[i] * profile[i] * (1 + 20 * max(bundle["importance"].get(name, 0.0), 0.0))
        out.append((weight, name, x[i], feats.get(name)))
    out.sort(reverse=True)
    reasons = []
    for _, name, z, raw in out[:n]:
        what = DESCRIPTIONS.get(name, name.replace("_", " "))
        raw_txt = f" ({raw:.3g})" if isinstance(raw, (int, float)) else ""
        reasons.append(f"{what}: {'higher' if z > 0 else 'lower'} than usual{raw_txt}, like {player}'s games")
    return reasons


def predict_side(game, color, bundle, top=3):
    """Prediction for one side of a parsed game."""
    feats, x = encode_side(game, color, bundle["prepare_meta"])
    proba = bundle["model"].predict_proba(x[None, :])[0]
    order = proba.argsort()[::-1]
    best = bundle["classes"][order[0]]
    return {
        "side": "white" if color == chess.WHITE else "black",
        "moves_analysed": feats["n_moves"],
        "time_class": L.time_class(game.headers),
        "top": [(bundle["classes"][i], float(proba[i])) for i in order[:top]],
        "reasons": explain(x, feats, best, bundle),
    }


def predict_pgn(text, bundle, side="both", max_moves=None, top=3):
    """Predictions for every game in a PGN text: [{"game": i, "error"| "sides": [...]}]."""
    results = []
    for i, raw in enumerate(L.split_games(text), start=1):
        game = L.parse(raw)
        if game is None or game.errors:
            results.append({"game": i, "error": "could not read this game"})
            continue
        tcl = L.time_class(game.headers)
        if "Variant" in game.headers or "FEN" in game.headers or tcl not in config.KEPT_TIME_CLASSES:
            results.append(
                {"game": i, "error": f"only standard bullet/blitz/rapid games are supported (got {tcl})"}
            )
            continue
        game = truncate(game, max_moves)
        sides = []
        n_plies = sum(1 for _ in game.mainline_moves())
        for color in SIDES[side]:
            n_own = (n_plies + 1) // 2 if color == chess.WHITE else n_plies // 2
            if n_own < config.MIN_MOVES:
                sides.append(
                    {
                        "side": "white" if color == chess.WHITE else "black",
                        "error": f"fewer than {config.MIN_MOVES} moves",
                    }
                )
                continue
            sides.append(predict_side(game, color, bundle, top))
        results.append(
            {
                "game": i,
                "headers": {k: game.headers.get(k, "?") for k in ("White", "Black", "Date")},
                "sides": sides,
            }
        )
    return results


def print_results(results):
    for res in results:
        if "error" in res:
            print(f"Game {res['game']}: {res['error']}")
            continue
        h = res["headers"]
        print(f"\nGame {res['game']}  (PGN says: {h['White']} vs {h['Black']}, {h['Date']})")
        for s in res["sides"]:
            if "error" in s:
                print(f"  {s['side']}: skipped, {s['error']}")
                continue
            ranking = "   ".join(f"{p} {prob:.0%}" for p, prob in s["top"])
            print(f"  {s['side']} side ({s['moves_analysed']} moves, {s['time_class']}): {ranking}")
            for r in s["reasons"]:
                print(f"      - {r}")
