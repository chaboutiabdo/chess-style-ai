"""How well does the saved model recognise players from INCOMPLETE games? (spec phase 9)

Takes a deterministic sample of TEST games (never seen in training), cuts each
one to the first N moves of the tracked player's side, and scores the saved
best model on every cut. Writes output/reports/partial_games.csv and .md.

  python -m chess_style_ai.main partial [--sample 3000]

Note: the model was trained on complete games; a cut game looks different
(e.g. no endgame yet), so this measures the full-game model on partial input.
"""

import csv
import hashlib
import re

import numpy as np
import pandas as pd

from chess_style_ai import config
from chess_style_ai.prediction.predict_game import encode_side, load_model, truncate
from chess_style_ai.preprocessing import pgn_loader as L
from chess_style_ai.training import evaluate as E
from chess_style_ai.training.train import md_table

LENGTHS = [10, 15, 20, 30, None]  # None = the complete game
LINK_HEADER = re.compile(r'\[Link "([^"]*)"\]')

_META = None  # set in each worker process by _init


def _init(meta):
    global _META
    _META = meta


def _features_for_cuts(task):
    """Worker: (player, raw) -> (player, time_class, {length: encoded vector})."""
    player, raw = task
    game = L.parse(raw)
    color = L.player_color(game.headers, player)
    out = {}
    for n in LENGTHS:
        _, x = encode_side(truncate(game, n), color, _META)
        out[n] = x
    return player, L.time_class(game.headers), out


def sample_test_games(rows, size):
    """Deterministic sample of (game_id, player) from the test split."""
    test = sorted(
        ((r["game_id"], r["player"]) for r in rows if r["split"] == "test"),
        key=lambda k: hashlib.sha1("|".join(k).encode()).hexdigest(),
    )
    return set(test[:size])


def run(sample=3000, workers=None, out_dir=config.OUTPUT_DIR):
    bundle = load_model()
    with open(out_dir / "game_features.csv", encoding="utf-8") as f:
        wanted = sample_test_games(csv.DictReader(f), sample)
    tasks = []
    for player, paths in L.player_sources():
        for path in paths:
            for raw in L.split_games(path.read_text(encoding="utf-8")):
                m = LINK_HEADER.search(raw)
                if m:
                    gid = L.game_id_and_fingerprint({"Link": m.group(1)}, "")[0]
                    if (gid, player) in wanted:
                        tasks.append((player, raw))
    print(f"partial-game evaluation on {len(tasks)} test games")

    idx = {c: i for i, c in enumerate(bundle["classes"])}
    X = {n: [] for n in LENGTHS}
    y = []
    if workers == 1:
        _init(bundle["prepare_meta"])
        results = map(_features_for_cuts, tasks)
    else:
        import multiprocessing

        pool = multiprocessing.Pool(workers, initializer=_init, initargs=(bundle["prepare_meta"],))
        results = pool.imap(_features_for_cuts, tasks, chunksize=16)
    for player, _, cuts in results:
        y.append(idx[player])
        for n in LENGTHS:
            X[n].append(cuts[n])
    if workers != 1:
        pool.close()

    y = np.array(y)
    table = []
    for n in LENGTHS:
        proba = bundle["model"].predict_proba(np.array(X[n]))
        table.append(
            {
                "moves_per_side": "full game" if n is None else f"first {n}",
                "games": len(y),
                **E.metrics(y, proba),
            }
        )
    df = pd.DataFrame(table)
    rep = out_dir / "reports"
    df.to_csv(rep / "partial_games.csv", index=False)
    md = [
        "# Partial games",
        "",
        f"Model `{bundle['model_name']}` (trained on complete games), {len(y)} sampled test games, "
        "each cut to the first N moves of the tracked player.",
        "",
        md_table(
            df[
                [
                    "moves_per_side",
                    "games",
                    "macro_f1",
                    "accuracy",
                    "top3_accuracy",
                    "mean_conf_correct",
                    "mean_conf_wrong",
                ]
            ]
        ),
        "",
    ]
    (rep / "partial_games.md").write_text("\n".join(md), encoding="utf-8")
    print(df[["moves_per_side", "macro_f1", "accuracy", "top3_accuracy"]].round(3).to_string(index=False))
    return df
