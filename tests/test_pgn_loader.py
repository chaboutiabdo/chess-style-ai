"""Loading, parsing, filtering, ids, headers. Run: python -m unittest discover tests"""

import tempfile
import unittest
from pathlib import Path

import chess

from chess_style_ai.preprocessing import pgn_loader as L
from chess_style_ai.preprocessing.dataset_builder import game_rows
from tests.helpers import game, pgn


def drop_reason(text, player="abwnwas"):
    return game_rows(game(text), player)[0]


class Reading(unittest.TestCase):
    def test_split_games(self):
        texts = L.split_games(pgn() + "\n\n\n" + pgn(white="x", black="abwnwas", result="0-1"))
        self.assertEqual(len(texts), 2)
        self.assertIn('[White "x"]', texts[1])

    def test_corrupt_game_does_not_stop_the_rest(self):
        bad = pgn(moves="1. e4 e5 2. Ke8 Nf6")  # illegal move
        texts = L.split_games(pgn() + bad + pgn(Link=None))
        self.assertEqual(len(texts), 3)
        reasons = [drop_reason(t) for t in texts]
        self.assertEqual(reasons, [None, "parse_error", None])

    def test_folder_and_file_layouts(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "alice.pgn").write_text(pgn(), encoding="utf-8")
            (d / "bob").mkdir()
            (d / "bob" / "b.pgn").write_text(pgn(), encoding="utf-8")
            (d / "bob" / "a.pgn").write_text(pgn(), encoding="utf-8")
            src = L.player_sources(d)
            self.assertEqual([p for p, _ in src], ["alice", "bob"])
            self.assertEqual([x.name for x in src[1][1]], ["a.pgn", "b.pgn"])


class Filters(unittest.TestCase):
    def test_keeps_standard_game(self):
        self.assertIsNone(drop_reason(pgn()))

    def test_daily(self):
        self.assertEqual(drop_reason(pgn(TimeControl="1/86400")), "time_class_daily")

    def test_variant(self):
        self.assertEqual(drop_reason(pgn(Variant="Chess960")), "variant")

    def test_custom_fen(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        self.assertEqual(drop_reason(pgn(SetUp="1", FEN=fen)), "custom_fen")

    def test_missing_or_bad_time_control(self):
        self.assertEqual(drop_reason(pgn(TimeControl=None)), "time_class_unknown")
        self.assertEqual(drop_reason(pgn(TimeControl="-")), "time_class_unknown")

    def test_too_few_moves(self):
        short = "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5"  # white made 4 moves
        self.assertEqual(drop_reason(pgn(moves=short, result="*")), "too_few_moves")
        # black made only 3 moves in the same game
        self.assertEqual(drop_reason(pgn(moves=short, result="*"), "weli55"), "too_few_moves")

    def test_player_not_in_game(self):
        self.assertEqual(drop_reason(pgn(white="someone", black="else")), "player_not_in_game")

    def test_player_match_is_case_insensitive(self):
        self.assertIsNone(drop_reason(pgn(), "ABWNWAS"))


class Headers(unittest.TestCase):
    def test_time_control_parse(self):
        self.assertEqual(L.parse_time_control("180+2"), (180, 2.0, False))
        self.assertEqual(L.parse_time_control("600"), (600, 0.0, False))
        self.assertEqual(L.parse_time_control("1/86400"), (None, None, True))
        self.assertEqual(L.parse_time_control("abc"), (None, None, False))

    def test_time_class_inference(self):
        cases = {
            "60": "bullet",
            "120+1": "bullet",
            "180": "blitz",
            "300+5": "blitz",
            "600": "rapid",
            "1/86400": "daily",
            "": "unknown",
            "abc": "unknown",
        }
        for tc, want in cases.items():
            self.assertEqual(L.time_class({"TimeControl": tc}), want, tc)

    def test_time_class_header_wins(self):
        self.assertEqual(L.time_class({"TimeClass": "Blitz", "TimeControl": "60"}), "blitz")
        self.assertEqual(L.time_class({"TimeClass": "weird", "TimeControl": "60"}), "unknown")

    def test_results_both_sides(self):
        cases = {
            ("1-0", chess.WHITE): "win",
            ("1-0", chess.BLACK): "loss",
            ("0-1", chess.WHITE): "loss",
            ("0-1", chess.BLACK): "win",
            ("1/2-1/2", chess.WHITE): "draw",
            ("1/2-1/2", chess.BLACK): "draw",
            ("*", chess.WHITE): "unknown",
        }
        for (res, color), want in cases.items():
            self.assertEqual(L.player_result(res, color), want, (res, color))

    def test_termination_names_removed(self):
        self.assertEqual(L.termination_type("abwnwas won by checkmate"), "checkmate")
        self.assertEqual(
            L.termination_type("Game drawn by timeout vs insufficient material"), "timeout_vs_insufficient"
        )
        self.assertEqual(L.termination_type("x won on time"), "timeout")
        self.assertEqual(L.termination_type(None), "other")

    def test_utc_datetime(self):
        self.assertEqual(
            L.utc_datetime({"UTCDate": "2021.04.28", "UTCTime": "03:10:48"}), "2021-04-28T03:10:48"
        )
        self.assertEqual(L.utc_datetime({}), "")


class Ids(unittest.TestCase):
    def test_valid_link(self):
        gid, fp = L.game_id_and_fingerprint(game(pgn()).headers, "e2e4")
        self.assertEqual(gid, "4636d720-a7cf-11eb-8f87-536974010001")
        self.assertEqual(len(fp), 20)

    def test_missing_or_malformed_link(self):
        for bad in (
            None,
            "garbage",
            "https://www.chess.com/game/live/not-a-uuid",
            "https://www.chess.com/game/live/zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz",
        ):
            gid, fp = L.game_id_and_fingerprint(game(pgn(Link=bad)).headers, "e2e4")
            self.assertEqual(gid, "fp:" + fp, bad)

    def test_fingerprint_hides_names(self):
        _, fp = L.game_id_and_fingerprint(game(pgn()).headers, "e2e4")
        self.assertNotIn("abwnwas", fp)


class KnownGame(unittest.TestCase):
    def test_known_game_row(self):
        reason, row, rows = game_rows(game(pgn()), "abwnwas")
        self.assertIsNone(reason)
        self.assertEqual((row["result"], row["termination"], row["n_moves"]), ("win", "checkmate", 9))
        self.assertEqual(row["first4"], "e4 Nh3 Ng5 Nf3")
        self.assertEqual(row["opp_elo"], 799)
        self.assertEqual(row["time_class"], "rapid")
        self.assertEqual(len(rows), 9)
        # first move has no reliable clock -> NA; then own clock to own clock
        self.assertEqual(row["think_s"].split()[:4], ["NA", "5.4", "1.8", "4.0"])


if __name__ == "__main__":
    unittest.main()
