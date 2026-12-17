"""Predicting unknown games: truncation, both sides, unsupported games, explanations."""

import unittest

import numpy as np

from chess_style_ai.prediction import predict_game as PG
from chess_style_ai.training import models as M
from chess_style_ai.training import train as T
from tests.helpers import game, pgn
from tests.test_prepare import dataset


def tiny_bundle():
    """A real (but meaningless) model trained through the same pipeline on fake rows."""
    d = T.matrices(dataset(), ["basic", "clock"])
    model = M.fit_model(M.random_forest(), d["X_train"], d["y_train"], d["w_train"])
    return {
        "model": model,
        "model_name": "random_forest",
        "classes": d["classes"],
        "features": d["features"],
        "prepare_meta": d["meta"],
        "profiles": T.profiles(d),
        "importance": {},
    }


class Truncate(unittest.TestCase):
    def test_cut_to_n_moves_per_side(self):
        g = game(pgn())
        self.assertEqual(len(list(PG.truncate(g, 3).mainline_moves())), 6)
        self.assertEqual(len(list(PG.truncate(g, None).mainline_moves())), 17)
        self.assertEqual(len(list(PG.truncate(g, 50).mainline_moves())), 17)
        self.assertEqual(len(list(g.mainline_moves())), 17)  # original untouched

    def test_clocks_survive_truncation(self):
        cut = PG.truncate(game(pgn()), 3)
        self.assertEqual([n.clock() for n in cut.mainline()][:2], [1800.0, 1800.0])


class Predict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = tiny_bundle()

    def test_both_sides_and_unsupported_game(self):
        text = pgn() + pgn(TimeControl="1/86400")
        res = PG.predict_pgn(text, self.bundle)
        self.assertEqual([s["side"] for s in res[0]["sides"]], ["white", "black"])
        for s in res[0]["sides"]:
            probs = [p for _, p in s["top"]]
            self.assertAlmostEqual(sum(probs), 1.0, places=6)  # 2 classes, top 3 -> both shown
            self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertIn("error", res[1])

    def test_partial_game_too_short(self):
        res = PG.predict_pgn(pgn(), self.bundle, side="white", max_moves=3)
        self.assertIn("error", res[0]["sides"][0])
        res = PG.predict_pgn(pgn(), self.bundle, side="white", max_moves=6)
        self.assertEqual(res[0]["sides"][0]["moves_analysed"], 6)

    def test_names_are_not_used(self):
        a = PG.predict_pgn(pgn(), self.bundle, side="white")[0]["sides"][0]["top"]
        b = PG.predict_pgn(pgn(white="anonymous", black="x"), self.bundle, side="white")[0]["sides"][0]["top"]
        self.assertEqual([p for p, _ in a], [p for p, _ in b])
        for (_, pa), (_, pb) in zip(a, b, strict=False):  # parallel tree sums can differ in the last digit
            self.assertAlmostEqual(pa, pb, places=9)


class Explain(unittest.TestCase):
    def test_shared_unusual_habit_is_reported(self):
        bundle = {
            "features": ["fast_moves_pct", "check_rate", "first4=e4 e5 Nf3 Nc6"],
            "profiles": {"amy": np.array([1.5, -1.0, 2.0])},
            "importance": {},
        }
        x = np.array([2.0, 1.0, 1.0])  # fast like amy; checks opposite to amy; one-hot ignored
        reasons = PG.explain(x, {"fast_moves_pct": 0.4}, "amy", bundle)
        self.assertEqual(len(reasons), 1)
        self.assertIn("under 1 second", reasons[0])
        self.assertIn("amy", reasons[0])


if __name__ == "__main__":
    unittest.main()
