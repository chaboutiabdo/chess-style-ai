"""Build both datasets in ONE pass per game.

  output/game_features.csv        one row per (game_id, player)       - dataset 1
  output/position_features.csv.gz one row per decision of that player - dataset 2

Both come from the same replay (features.walk) and the same position rows, so
they are consistent by construction: a game row's n_moves == its number of
position rows, and every game-level aggregate is computed from those rows.

Steps: parse -> filter -> extract (in parallel) -> dedup -> chronological split
-> write. Output is deterministic: same input, byte-identical files.
"""

import csv
import gzip
import io
import multiprocessing
from collections import Counter
from contextlib import contextmanager

import chess

from chess_style_ai import config
from chess_style_ai.features import position_features, registry
from chess_style_ai.features.common import SideContext
from chess_style_ai.features.walk import walk
from chess_style_ai.preprocessing import pgn_loader as L

SPLIT_COL = position_features.COLUMNS.index("split")


def fmt(v):
    """Python value -> CSV value (None -> NA, floats rounded to 4 decimals)."""
    if v is None:
        return config.NA
    return round(v, 4) if isinstance(v, float) else v


def extract_side(game, color):
    """(game_features, position_rows) for ONE side of a game.
    Used for training rows, and later for unknown games: call it once with
    chess.WHITE and once with chess.BLACK so both sides are scored separately."""
    base, inc, _ = L.parse_time_control(game.headers.get("TimeControl"))
    plies = walk(game, base, inc)
    rows = position_features.rows(plies, color)
    ctx = SideContext(plies=plies, color=color, rows=rows, base=base, inc=inc)
    feats = {}
    for module in registry.MODULES:
        feats.update(module.features(ctx))
    feats["moves"] = " ".join(p.move.uci() for p in plies)
    feats["player_moves_san"] = " ".join(r["move_san"] for r in rows)
    feats["player_moves_uci"] = " ".join(r["move_uci"] for r in rows)
    feats["think_s"] = " ".join(
        config.NA if r["think_s"] is None else str(round(r["think_s"], 2)) for r in rows
    )
    return feats, rows


def game_rows(game, player):
    """(drop_reason, game_row, position_rows) for the tracked `player` in a parsed game."""
    reason = L.filter_reason(game)
    if reason:
        return reason, None, None
    h = game.headers
    color = L.player_color(h, player)
    if color is None:
        return "player_not_in_game", None, None
    n_plies = sum(1 for _ in game.mainline_moves())
    own_moves = (n_plies + 1) // 2 if color == chess.WHITE else n_plies // 2
    if own_moves < config.MIN_MOVES:
        return "too_few_moves", None, None

    feats, rows = extract_side(game, color)
    game_id, fingerprint = L.game_id_and_fingerprint(h, feats["moves"])
    base, inc, _ = L.parse_time_control(h.get("TimeControl"))
    opp_elo = h.get("BlackElo" if color == chess.WHITE else "WhiteElo", "")
    row = {
        "player": player,
        "game_id": game_id,
        "fingerprint": fingerprint,
        "fold": L.fold_of(game_id),
        "split": "",
        "utc_datetime": L.utc_datetime(h),
        "opp_elo": int(opp_elo) if opp_elo.isdigit() else None,
        "eco": h.get("ECO") or None,
        "time_class": L.time_class(h),
        "base_s": base,
        "inc_s": inc,
        "result": L.player_result(h.get("Result"), color),
        "termination": L.termination_type(h.get("Termination")),
        **feats,
    }
    for r in rows:
        r["game_id"], r["player"], r["split"] = game_id, player, ""
    return None, row, rows


def process(task):
    """Worker: (player, raw_text) -> (player, drop_reason, game_row, position_rows_as_lists)."""
    player, raw = task
    game = L.parse(raw)
    if game is None:
        return player, "parse_error", None, None
    try:
        reason, row, rows = game_rows(game, player)
    except Exception:  # one odd game must not kill a long run; it is counted and reported
        return player, "feature_error", None, None
    if rows is not None:
        rows = [[fmt(r[c]) for c in position_features.COLUMNS] for r in rows]
    return player, reason, row, rows


def assign_split(games, fraction=config.TEST_FRACTION):
    """Latest `fraction` of each player's games (by utc_datetime) -> 'test'.
    A game_id that is test for one player is test for every player (no leakage).
    Missing dates sort first, i.e. count as oldest."""
    by_player = {}
    for g in games:
        by_player.setdefault(g["player"], []).append(g)
    test_ids = set()
    for gs in by_player.values():
        gs = sorted(gs, key=lambda g: (g["utc_datetime"], g["game_id"]))
        n_test = round(len(gs) * fraction)
        test_ids.update(g["game_id"] for g in gs[len(gs) - n_test :])
    for g in games:
        g["split"] = "test" if g["game_id"] in test_ids else "train"


@contextmanager
def _mapper(workers):
    """Ordered map: plain map for workers == 1 (tests), otherwise a process pool."""
    if workers == 1:
        yield map
        return
    with multiprocessing.Pool(workers) as pool:
        yield lambda f, items: pool.imap(f, items, chunksize=32)


def _gz(path, mode):
    """Text handle on a gzip file with a fixed timestamp (reproducible bytes)."""
    return io.TextIOWrapper(gzip.GzipFile(path, mode + "b", mtime=0), encoding="utf-8", newline="")


def build(sources, out_dir=config.OUTPUT_DIR, workers=None):
    """sources: [(player, [raw game texts])]. Writes both datasets, returns (games, stats)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {p: Counter() for p, _ in sources}
    games, seen_ids, seen_fps = [], set(), set()
    tmp = out_dir / "position_features.tmp.csv.gz"
    tasks = ((p, raw) for p, raws in sources for raw in raws)

    with _gz(tmp, "w") as f, _mapper(workers) as imap:
        w = csv.writer(f, lineterminator="\n")
        for player, reason, row, pos_rows in imap(process, tasks):
            st = stats[player]
            if reason:
                st[reason] += 1
                continue
            id_key, fp_key = (row["game_id"], player), (row["fingerprint"], player)
            if id_key in seen_ids or fp_key in seen_fps:
                st["duplicate"] += 1
                continue
            seen_ids.add(id_key)
            seen_fps.add(fp_key)
            st["kept"] += 1
            games.append(row)
            w.writerows(pos_rows)

    assign_split(games)
    with open(out_dir / "game_features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(registry.GAME_COLUMNS)
        w.writerows([fmt(g[c]) for c in registry.GAME_COLUMNS] for g in games)

    # second pass over positions: fill in the split decided above
    split_of = {(g["game_id"], g["player"]): g["split"] for g in games}
    gi, pi = position_features.COLUMNS.index("game_id"), position_features.COLUMNS.index("player")
    with _gz(tmp, "r") as src, _gz(out_dir / "position_features.csv.gz", "w") as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(position_features.COLUMNS)
        for rec in csv.reader(src):
            rec[SPLIT_COL] = split_of[(rec[gi], rec[pi])]
            w.writerow(rec)
    tmp.unlink()
    return games, stats
