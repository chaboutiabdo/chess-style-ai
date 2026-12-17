"""End-to-end dataset building: dedup, split, consistency, leakage, determinism."""

import csv
import gzip
import statistics
import tempfile
import unittest
from pathlib import Path

from chess_style_ai.features import registry
from chess_style_ai.preprocessing.dataset_builder import build
from tests.helpers import link, pgn

LONGER = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Bxc6 dxc6 5. Nxe5 Qe7 6. d4 Qxe5 7. dxe5 Bf5"


def dated(i, white="alice", black="zed", day=None):
    """Game i on day `day` (default i), unique link."""
    return pgn(
        moves=LONGER, result="*", white=white, black=black, UTCDate=f"2022.01.{(day or i):02d}", Link=link(i)
    )


def run(sources):
    """Build into a temp dir; return (games, stats, game_csv_rows, position_csv_rows, dir)."""
    d = Path(tempfile.mkdtemp())
    games, stats = build(sources, out_dir=d, workers=1)
    with open(d / "game_features.csv", encoding="utf-8") as f:
        game_csv = list(csv.DictReader(f))
    with gzip.open(d / "position_features.csv.gz", "rt", encoding="utf-8") as f:
        pos_csv = list(csv.DictReader(f))
    return games, stats, game_csv, pos_csv, d


class Build(unittest.TestCase):
    def test_columns_exact(self):
        games, *_ = run([("abwnwas", [pgn()])])
        self.assertEqual(set(games[0]), set(registry.GAME_COLUMNS))

    def test_positions_match_games(self):
        _, _, game_csv, pos_csv, _ = run([("abwnwas", [pgn()]), ("alice", [dated(i) for i in range(1, 6)])])
        for g in game_csv:
            mine = [p for p in pos_csv if p["game_id"] == g["game_id"] and p["player"] == g["player"]]
            self.assertEqual(len(mine), int(g["n_moves"]))
            self.assertTrue(all(p["split"] == g["split"] for p in mine))
            iso = statistics.mean(float(p["own_isolated"]) for p in mine)
            self.assertAlmostEqual(float(g["isolated_avg"]), round(iso, 4), places=4)

    def test_two_tracked_players_same_game(self):
        text = pgn()
        games, *_ = run([("abwnwas", [text]), ("weli55", [text])])
        self.assertEqual(len(games), 2)
        self.assertEqual({g["color_white"] for g in games}, {0, 1})
        self.assertEqual(games[0]["game_id"], games[1]["game_id"])
        self.assertEqual(games[0]["fold"], games[1]["fold"])
        self.assertEqual({g["result"] for g in games}, {"win", "loss"})

    def test_duplicates(self):
        _, stats, *_ = run([("abwnwas", [pgn(), pgn()])])
        self.assertEqual((stats["abwnwas"]["kept"], stats["abwnwas"]["duplicate"]), (1, 1))
        _, stats, *_ = run([("abwnwas", [pgn(Link=None), pgn(Link="garbage")])])
        self.assertEqual(stats["abwnwas"]["duplicate"], 1)  # caught by fingerprint

    def test_drop_reasons_counted(self):
        _, stats, *_ = run(
            [("abwnwas", [pgn(), pgn(TimeControl="1/86400", Link=link(9)), "garbage that is not pgn"])]
        )
        st = stats["abwnwas"]
        self.assertEqual(st["kept"], 1)
        self.assertEqual(st["time_class_daily"], 1)
        self.assertEqual(sum(st.values()), 3)  # garbage text is dropped (and counted), never crashes


class Split(unittest.TestCase):
    def test_latest_20_percent_per_player(self):
        games, *_ = run([("alice", [dated(i) for i in range(1, 11)])])
        test_days = sorted(g["utc_datetime"][:10] for g in games if g["split"] == "test")
        self.assertEqual(test_days, ["2022-01-09", "2022-01-10"])
        train_max = max(g["utc_datetime"] for g in games if g["split"] == "train")
        self.assertLess(train_max, min(g["utc_datetime"] for g in games if g["split"] == "test"))

    def test_shared_game_same_split(self):
        # Game 5 is alice's newest (test for alice) but old for bob -> must be test for both.
        shared = dated(5, white="alice", black="bob")
        alice = [dated(i) for i in range(1, 5)] + [shared]
        bob = [shared] + [dated(i, white="bob") for i in range(6, 11)]
        games, *_ = run([("alice", alice), ("bob", bob)])
        rows = [g for g in games if g["utc_datetime"].startswith("2022-01-05")]
        self.assertEqual(len(rows), 2)
        self.assertEqual({g["split"] for g in rows}, {"test"})


class Leakage(unittest.TestCase):
    def test_no_identity_in_outputs(self):
        text = pgn()
        _, _, game_csv, pos_csv, _ = run([("abwnwas", [text]), ("weli55", [text])])
        for rows in (game_csv, pos_csv):
            for r in rows:
                blob = " ".join(v for k, v in r.items() if k != "player").lower()
                for bad in ("abwnwas", "weli55", "chess.com", "http"):
                    self.assertNotIn(bad, blob)
                if r["player"] == "abwnwas":
                    self.assertNotIn("1204", blob)  # own Elo never written (opp Elo 799 is META)

    def test_no_identity_columns_are_features(self):
        for bad in ["player", "game_id", "fingerprint", "opp_elo", "eco", "utc_datetime", "split", "fold"]:
            self.assertNotIn(bad, registry.ALL_FEATURES)
        self.assertNotIn("opening", registry.DEFAULT_GROUPS)


class Determinism(unittest.TestCase):
    def test_same_bytes_twice(self):
        sources = [("abwnwas", [pgn()]), ("alice", [dated(i) for i in range(1, 6)])]
        *_, d1 = run(sources)
        *_, d2 = run(sources)
        for name in ("game_features.csv", "position_features.csv.gz"):
            self.assertEqual((d1 / name).read_bytes(), (d2 / name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
