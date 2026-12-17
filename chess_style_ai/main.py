"""Command line entry point.

python -m chess_style_ai.main download user1 user2   # fetch chess.com PGNs
python -m chess_style_ai.main build [--workers N]    # PGN -> game + position datasets
python -m chess_style_ai.main prepare [--groups basic clock ...]  # model-ready train/test
python -m chess_style_ai.main train [--models xgboost ...]       # compare models -> output/reports
python -m chess_style_ai.main predict game.pgn [--side both] [--moves N]  # who played it?
python -m chess_style_ai.main partial [--sample 3000]            # accuracy on first 10/15/20/30 moves
"""

import argparse
import csv

from chess_style_ai import config
from chess_style_ai.features import registry


def cmd_download(args):
    from chess_style_ai.preprocessing.download_chesscom import download

    for user in args.users:
        download(user)


def cmd_build(args):
    from chess_style_ai.preprocessing import dataset_builder, pgn_loader

    sources = [
        (player, [raw for path in paths for raw in pgn_loader.split_games(path.read_text(encoding="utf-8"))])
        for player, paths in pgn_loader.player_sources()
    ]
    games, stats = dataset_builder.build(sources, workers=args.workers)

    for player, st in stats.items():
        dropped = ", ".join(f"{k}={v}" for k, v in sorted(st.items()) if k != "kept")
        split = [g["split"] for g in games if g["player"] == player]
        print(
            f"{player:<20} kept={st['kept']:<6} train={split.count('train'):<6} "
            f"test={split.count('test'):<5} {dropped}"
        )
    n_pos = sum(g["n_moves"] for g in games)
    print(f"TOTAL game rows: {len(games)}  position rows: {n_pos}  -> {config.OUTPUT_DIR}")
    feature_summary()


def feature_summary(path=None):
    """Warn about features that are (almost) always NA or constant."""
    path = path or config.OUTPUT_DIR / "game_features.csv"
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("\nfeature check (NA share, distinct values):")
    for c in registry.ALL_FEATURES:
        vals = [r[c] for r in rows]
        na = vals.count(config.NA) / len(vals)
        distinct = len(set(vals) - {config.NA})
        flag = "  <-- check" if na > 0.9 or distinct <= 1 else ""
        print(f"  {c:<28} NA={na:6.1%}  distinct={distinct:<6}{flag}")


def cmd_prepare(args):
    from chess_style_ai.training import prepare

    prepare.run(args.groups)


def cmd_train(args):
    from chess_style_ai.training import train

    train.run(args.models, all_games=args.all_games)


def cmd_predict(args):
    from pathlib import Path

    from chess_style_ai.prediction import predict_game as PG

    text = Path(args.pgn).read_text(encoding="utf-8")
    PG.print_results(PG.predict_pgn(text, PG.load_model(), args.side, args.moves, args.top))


def cmd_partial(args):
    from chess_style_ai.prediction import predict_partial_game

    predict_partial_game.run(args.sample, args.workers)


def cmd_serve(args):
    from chess_style_ai.web.server import serve

    serve(args.host, args.port)


def main():
    parser = argparse.ArgumentParser(prog="chess_style_ai")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="download chess.com games")
    p.add_argument("users", nargs="+")
    p.set_defaults(func=cmd_download)
    p = sub.add_parser("build", help="build game_features.csv and position_features.csv.gz")
    p.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("prepare", help="build model-ready train/test files")
    p.add_argument(
        "--groups", nargs="+", choices=list(registry.FEATURE_GROUPS), default=registry.DEFAULT_GROUPS
    )
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("train", help="compare models, ablations, importance -> output/reports")
    p.add_argument(
        "--models",
        nargs="+",
        choices=["random_forest", "xgboost", "svm"],
        default=["random_forest", "xgboost", "svm"],
    )
    p.add_argument(
        "--all-games",
        nargs="+",
        default=[],
        metavar="PLAYER",
        help="also train the SAVED model on these players' test games (evaluation is unaffected)",
    )
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("predict", help="who played this PGN? (each side separately)")
    p.add_argument("pgn", help="path to a .pgn file (one or more games)")
    p.add_argument("--side", choices=["white", "black", "both"], default="both")
    p.add_argument("--moves", type=int, default=None, help="use only the first N moves of each side")
    p.add_argument("--top", type=int, default=3)
    p.set_defaults(func=cmd_predict)
    p = sub.add_parser("partial", help="evaluate the model on test games cut to 10/15/20/30 moves")
    p.add_argument("--sample", type=int, default=3000)
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(func=cmd_partial)
    p = sub.add_parser("serve", help="local website: paste a chess.com link, see who played it")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
