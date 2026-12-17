"""Training utilities: metrics, baseline, model fitting, data matrices."""

import unittest

import numpy as np

from chess_style_ai.training import evaluate as E
from chess_style_ai.training import models as M
from chess_style_ai.training import train as T
from tests.test_prepare import dataset


class Metrics(unittest.TestCase):
    def test_perfect_and_wrong(self):
        y = [0, 1, 2]
        perfect = np.eye(3)
        m = E.metrics(y, perfect)
        self.assertEqual((m["accuracy"], m["macro_f1"], m["top3_accuracy"]), (1.0, 1.0, 1.0))
        # predict class 0 for everything, with the true class second-best
        proba = np.array([[0.6, 0.3, 0.1], [0.6, 0.4, 0.0], [0.5, 0.1, 0.4]])
        m = E.metrics(y, proba)
        self.assertAlmostEqual(m["accuracy"], 1 / 3)
        self.assertAlmostEqual(m["mean_conf_correct"], 0.6)
        self.assertAlmostEqual(m["mean_conf_wrong"], 0.55)

    def test_majority_baseline(self):
        m = E.majority_baseline([1, 1, 0], [1, 0, 1, 1], 2)
        self.assertEqual(m["accuracy"], 0.75)

    def test_per_player(self):
        df = E.per_player([0, 1], np.eye(2), ["a", "b"])
        self.assertEqual(list(df.player), ["a", "b"])
        self.assertEqual(list(df.recall), [1.0, 1.0])


class Models(unittest.TestCase):
    def test_every_model_fits_with_weights(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(c * 3, 1, size=(30, 4)) for c in range(3)])
        y = np.repeat([0, 1, 2], 30)
        w = np.where(y == 0, 2.0, 1.0)
        for name, factory in M.MODELS.items():
            model = M.fit_model(factory(), X, y, w)
            proba = model.predict_proba(X)
            self.assertEqual(proba.shape, (90, 3), name)
            self.assertGreater((proba.argmax(1) == y).mean(), 0.9, name)


class Data(unittest.TestCase):
    def test_matrices(self):
        d = T.matrices(dataset(), ["basic", "clock"])
        self.assertEqual(d["classes"], ["big", "small"])
        self.assertEqual(d["X_train"].shape[1], len(d["features"]))
        self.assertEqual(len(d["X_test"]), 12)
        self.assertNotIn("player", d["features"])

    def test_group_of(self):
        self.assertEqual(T.group_of("think_cv"), "clock")
        self.assertEqual(T.group_of("first4=e4 e5 Nf3 Nc6"), "opening")
        self.assertEqual(T.group_of("first_move=_other"), "opening")


if __name__ == "__main__":
    unittest.main()
