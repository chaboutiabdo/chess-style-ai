"""Model-ready files: split use, balancing, input selection, encoding."""

import unittest

from chess_style_ai.features import registry
from chess_style_ai.training import prepare as P


def row(player, game_id, split, **over):
    """A fake game_features.csv row (strings, like csv.DictReader gives)."""
    r = {c: "1" for c in registry.ALL_FEATURES}
    r.update(first_move="e4", first4="e4 Nf3 Bc4 O-O")
    r.update(player=player, game_id=game_id, split=split, fold="0", time_class="rapid")
    r.update(over)
    return r


def dataset():
    rows = [row("big", f"b{i}", "test" if i >= 40 else "train") for i in range(50)]
    rows += [row("small", f"s{i}", "test" if i >= 8 else "train", first_move="d4") for i in range(10)]
    return rows


class Split(unittest.TestCase):
    def test_uses_split_column_and_test_untouched(self):
        train, test, _ = P.prepare(dataset(), cap=5)
        self.assertEqual(len(test), 12)
        self.assertTrue(all("sample_weight" not in r for r in test))
        self.assertEqual({r["game_id"] for r in test}, {f"b{i}" for i in range(40, 50)} | {"s8", "s9"})


class Balance(unittest.TestCase):
    def test_cap_is_deterministic(self):
        a, _, _ = P.prepare(dataset(), cap=5)
        b, _, _ = P.prepare(list(reversed(dataset())), cap=5)
        self.assertEqual(sum(r["player"] == "big" for r in a), 5)
        self.assertEqual(a, b)

    def test_equal_total_weight_per_player(self):
        train, _, _ = P.prepare(dataset(), cap=100)
        totals = {}
        for r in train:
            totals[r["player"]] = totals.get(r["player"], 0) + r["sample_weight"]
        self.assertAlmostEqual(totals["big"], totals["small"], places=3)


class Inputs(unittest.TestCase):
    def test_default_excludes_opening_and_ids(self):
        _, _, meta = P.prepare(dataset())
        for bad in ["player", "game_id", "fold", "split", "first_move", "first4"] + registry.META:
            self.assertNotIn(bad, meta["features"])
        self.assertNotIn("opening", meta["groups"])

    def test_opening_group_on_request(self):
        _, test, meta = P.prepare(
            dataset() + [row("small", "x", "test", first_move="a3")], groups=["basic", "opening"]
        )
        self.assertIn("first_move=e4", meta["features"])
        self.assertNotIn("first_move=a3", meta["features"])  # vocab learned on train only
        x = next(r for r in test if r["game_id"] == "x")
        self.assertEqual(x["first_move=_other"], 1.0)

    def test_na_filled_with_train_median(self):
        rows = dataset()
        rows[1]["think_cv"] = "NA"
        rows[2]["think_cv"] = "9"
        train, _, meta = P.prepare(rows, groups=["clock"], normalize=False)
        self.assertEqual(meta["fill"]["think_cv"], 1.0)
        self.assertEqual(next(r for r in train if r["game_id"] == "b1")["think_cv"], 1.0)

    def test_time_class_normalisation(self):
        # bullet games are fast for everyone: after normalisation a bullet game is
        # compared with other bullet games, not with rapid games.
        rows = [
            row("big", f"b{i}", "train", time_class="bullet", fast_moves_pct=str(0.8 + i % 2 * 0.1))
            for i in range(10)
        ]
        rows += [
            row("small", f"s{i}", "train", time_class="rapid", fast_moves_pct=str(0.1 + i % 2 * 0.1))
            for i in range(10)
        ]
        rows += [
            row("big", "t1", "test", time_class="bullet", fast_moves_pct="0.85"),
            row("small", "t2", "test", time_class="rapid", fast_moves_pct="0.15"),
        ]
        _, test, meta = P.prepare(rows, groups=["clock"])
        self.assertAlmostEqual(meta["tc_stats"]["bullet"]["fast_moves_pct"][0], 0.85)
        # both test games sit exactly at their own time class mean -> 0
        self.assertAlmostEqual(test[0]["fast_moves_pct"], 0.0)
        self.assertAlmostEqual(test[1]["fast_moves_pct"], 0.0)

    def test_unseen_time_class_rejected(self):
        with self.assertRaises(ValueError):
            P.prepare(dataset() + [row("big", "z", "test", time_class="daily")])

    def test_unknown_group_rejected(self):
        with self.assertRaises(ValueError):
            P.prepare(dataset(), groups=["nope"])


if __name__ == "__main__":
    unittest.main()
