"""Link parsing for the website (no network: only the parts that run before any request)."""

import unittest

import numpy as np

from chess_style_ai.prediction import predict_game as PG
from chess_style_ai.preprocessing.download_chesscom import GAME_LINK_RE, game_pgn
from chess_style_ai.web import engine
from chess_style_ai.web.server import analyse
from tests.helpers import pgn


class Links(unittest.TestCase):
    def test_game_id_is_extracted(self):
        for link, gid in [
            ("https://www.chess.com/game/live/188533526754", "188533526754"),
            ("https://chess.com/game/188533526754/", "188533526754"),
            ("https://www.chess.com/analysis/game/live/188533526754?tab=review", "188533526754"),
            (
                "https://www.chess.com/game/live/48b307fc-ee51-11f1-9a87-dac83501000f",
                "48b307fc-ee51-11f1-9a87-dac83501000f",
            ),
        ]:
            self.assertEqual(GAME_LINK_RE.match(link).group(1), gid)

    def test_other_sites_are_rejected_before_any_request(self):
        for bad in [
            "https://evil.com/game/live/1",
            "https://www.chess.com.evil.com/game/1",
            "chess.com/game/1",
        ]:
            with self.assertRaises(ValueError):
                game_pgn(bad)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            analyse("   ", bundle=None)


class BrowserModel(unittest.TestCase):
    """web/model.json (what the website runs) must give the trained model's answers."""

    @classmethod
    def setUpClass(cls):
        cls.web = engine.load()

    def test_predicts_every_player_for_both_sides(self):
        res = PG.predict_pgn(pgn(), self.web, top=len(self.web["classes"]))[0]
        for side in res["sides"]:
            self.assertEqual(len(side["top"]), len(self.web["classes"]))
            self.assertAlmostEqual(sum(p for _, p in side["top"]), 1.0, places=5)

    @unittest.skipUnless(PG.MODEL_PATH.exists(), "trained model not present (output/ is not in git)")
    def test_same_probabilities_as_xgboost(self):
        trained = PG.load_model()
        a = PG.predict_pgn(pgn(), trained, top=len(trained["classes"]))[0]["sides"]
        b = PG.predict_pgn(pgn(), self.web, top=len(trained["classes"]))[0]["sides"]
        for sa, sb in zip(a, b, strict=True):
            self.assertEqual([n for n, _ in sa["top"]], [n for n, _ in sb["top"]])
            np.testing.assert_allclose([p for _, p in sa["top"]], [p for _, p in sb["top"]], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
