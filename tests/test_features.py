"""Game-level feature groups on short scripted games with hand-checked answers."""

import statistics
import unittest

import chess

from chess_style_ai.features.common import exchanges
from chess_style_ai.features.walk import walk
from tests.helpers import KNOWN_MOVES, game, pgn, side

W, B = chess.WHITE, chess.BLACK
RUY_EXCHANGE = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Bxc6 dxc6 5. Nxe5 Qe7"
QUEEN_TRADE = "1. d4 e5 2. dxe5 d6 3. exd6 Qxd6 4. Qxd6 cxd6 5. Nc3 Nc6"


class Perspective(unittest.TestCase):
    def test_white_vs_black(self):
        w, wr = side(KNOWN_MOVES, W)
        b, br = side(KNOWN_MOVES, B)
        self.assertEqual((w["n_moves"], b["n_moves"]), (9, 8))
        self.assertEqual((len(wr), len(br)), (9, 8))
        self.assertEqual(b["first4"], "Nc6 Nf6 h6 Nb4")
        self.assertEqual((w["color_white"], b["color_white"]), (1, 0))
        self.assertTrue(all(r["color"] == "black" for r in br))


class Basic(unittest.TestCase):
    def test_piece_move_shares(self):
        f, _ = side(KNOWN_MOVES, W)
        self.assertAlmostEqual(f["pawn_move_pct"], 2 / 9)
        self.assertAlmostEqual(f["knight_move_pct"], 4 / 9)
        self.assertAlmostEqual(f["queen_move_pct"], 3 / 9)
        self.assertAlmostEqual(f["check_rate"], 1 / 9)
        self.assertAlmostEqual(f["capture_rate"], 1 / 9)
        self.assertEqual((f["castle_kingside"], f["castle_queenside"], f["castle_move_frac"]), (0, 0, 0.0))

    def test_castling(self):
        f, _ = side("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6", W)
        self.assertEqual((f["castle_kingside"], f["castle_queenside"]), (1, 0))
        self.assertEqual(f["castle_move_frac"], 1.0)


class Clock(unittest.TestCase):
    def test_first_move_and_missing_clock_are_na(self):
        moves = KNOWN_MOVES.replace("3. Ng5 {[%clk 0:29:52.8]}", "3. Ng5")
        f, rows = side(moves, W)
        thinks = [r["think_s"] for r in rows]
        self.assertIsNone(thinks[0])  # first move: unreliable on chess.com
        self.assertAlmostEqual(thinks[1], 5.4)
        self.assertEqual(thinks[2:4], [None, None])  # missing clock, and the move after it
        valid = [t for t in thinks if t is not None]
        self.assertEqual(f["n_clock_valid"], len(valid))
        self.assertAlmostEqual(f["avg_think_s"], statistics.mean(valid))
        self.assertAlmostEqual(f["pct_time_used"], sum(valid) / 1800)
        self.assertAlmostEqual(f["think_frac_avg"], statistics.mean(valid) / 1800)
        self.assertAlmostEqual(f["fast_moves_pct"], sum(t < 1 for t in valid) / len(valid))
        self.assertAlmostEqual(f["think_cv"], statistics.pstdev(valid) / statistics.mean(valid))

    def test_increment(self):
        # 180+2. White clock after move 1 = 179, after move 2 = 175 -> think 179 + 2 - 175 = 6
        moves = (
            "1. e4 {[%clk 0:02:59]} 1... e5 {[%clk 0:03:01]} "
            "2. Nf3 {[%clk 0:02:55]} 2... Nc6 {[%clk 0:03:00]}"
        )
        f, rows = side(moves, W, TimeControl="180+2")
        self.assertEqual([r["think_s"] for r in rows], [None, 6.0])
        self.assertAlmostEqual(f["pct_time_used"], 6.0 / (180 + 2 * 1))
        self.assertAlmostEqual(f["think_frac_avg"], 6.0 / (180 + 40 * 2))

    def test_no_clocks(self):
        f, _ = side("1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6", W)
        self.assertEqual(f["n_clock_valid"], 0)
        self.assertIsNone(f["avg_think_s"])
        self.assertIsNone(f["pct_time_used"])
        self.assertIsNone(f["think_cv"])


class Trading(unittest.TestCase):
    def test_exchange_vs_plain_capture(self):
        plies = walk(game(pgn(moves=RUY_EXCHANGE, result="*")), 1800, 0)
        exs = exchanges(plies)
        self.assertEqual(len(exs), 1)  # Bxc6 dxc6; 5.Nxe5 is a plain capture
        self.assertEqual((exs[0]["first_taken"], exs[0]["second_taken"]), (chess.KNIGHT, chess.BISHOP))

    def test_bishop_for_knight_from_both_sides(self):
        w, _ = side(RUY_EXCHANGE, W)
        b, _ = side(RUY_EXCHANGE, B)
        self.assertEqual((w["gave_B_got_N"], w["gave_N_got_B"]), (1, 0))
        self.assertEqual((b["gave_B_got_N"], b["gave_N_got_B"]), (0, 1))
        self.assertEqual((w["minor_exchanges"], b["minor_exchanges"]), (1, 1))
        self.assertAlmostEqual(w["exchange_init_rate"], 1 / 5)
        self.assertEqual(b["exchange_init_rate"], 0.0)
        self.assertEqual(w["even_exchange_share"], 1.0)
        self.assertIsNone(b["even_exchange_share"])  # black started no exchange

    def test_recapture_taken_and_skipped(self):
        b, _ = side(RUY_EXCHANGE, B)
        self.assertEqual(b["recapture_rate"], 1.0)  # 4...dxc6; after 5.Nxe5 no recapture was possible
        skipped, _ = side("1. e4 d5 2. exd5 Nf6 3. Nc3 a6", B)
        self.assertEqual(skipped["recapture_rate"], 0.0)  # 2...Qxd5 was legal, not played

    def test_declined_even_capture(self):
        declined, _ = side("1. e4 d5 2. Nc3 Nf6", W)
        self.assertEqual(declined["declined_even_capture_rate"], 1.0)  # exd5 available, not played
        taken, _ = side("1. e4 d5 2. exd5 Nf6", W)
        self.assertEqual(taken["declined_even_capture_rate"], 0.0)

    def test_queen_exchange_initiator(self):
        w, _ = side(QUEEN_TRADE, W)
        b, _ = side(QUEEN_TRADE, B)
        self.assertEqual((w["queen_exchange"], w["queen_exchange_init"]), (1, 1))
        self.assertEqual((b["queen_exchange"], b["queen_exchange_init"]), (1, 0))
        # d6 sequence exd6 Qxd6 Qxd6 cxd6 = two non-overlapping pairs: P-for-P then Q-for-Q
        self.assertEqual(w["pawn_exchanges"], 1)


class MinorPieces(unittest.TestCase):
    def test_conditional_on_center(self):
        # 4.Bxc6 happens with e4/e5 locked -> closed center
        w, _ = side(RUY_EXCHANGE, W)
        b, _ = side(RUY_EXCHANGE, B)
        self.assertEqual(w["gave_knight_share_closed"], 0.0)  # white gave a bishop
        self.assertEqual(b["gave_knight_share_closed"], 1.0)  # black gave a knight
        self.assertIsNone(w["gave_knight_share_open"])

    def test_snapshot_needs_20_moves(self):
        w, _ = side(RUY_EXCHANGE, W)
        self.assertIsNone(w["knights_left_m20"])

    def test_outpost_share(self):
        fen = "4k3/8/8/8/4P3/8/8/3NK3 w - - 0 1"
        f, rows = side("1. Nc3 Ke7 2. Nd5+ Ke6 3. Kd2 Kd6", W, fen=fen)
        self.assertEqual([r["knight_outposts"] for r in rows], [0, 0, 1])
        self.assertAlmostEqual(f["outpost_pct"], 1 / 3)


class PawnsAndCenter(unittest.TestCase):
    def test_game_value_is_mean_of_position_rows(self):
        f, rows = side(RUY_EXCHANGE, B)
        self.assertAlmostEqual(f["isolated_avg"], statistics.mean(r["own_isolated"] for r in rows))
        self.assertAlmostEqual(f["center_pawns_avg"], statistics.mean(r["own_center_pawns"] for r in rows))

    def test_tension_resolved_vs_kept(self):
        resolved, _ = side("1. e4 d5 2. exd5 Nf6", W)
        kept, _ = side("1. e4 d5 2. Nc3 Nf6", W)
        self.assertEqual(resolved["tension_resolve_rate"], 1.0)
        self.assertEqual(kept["tension_resolve_rate"], 0.0)

    def test_open_and_lock_moves(self):
        _, rows = side("1. e4 d5 2. exd5 Nf6", W)
        self.assertEqual([r["opens_center"] for r in rows], [0, 1])
        _, rows = side("1. e4 e6 2. d4 d5 3. e5 c5", W)
        self.assertEqual([r["locks_center"] for r in rows], [0, 0, 1])
        _, rows = side("1. e4 e5 2. Nf3 Nc6", B)
        self.assertEqual([r["locks_center"] for r in rows], [1, 0])

    def test_pawn_break_rate(self):
        f, rows = side("1. e4 d5 2. Nc3 Nf6", B)
        self.assertEqual(rows[0]["is_pawn_break"], 1)  # ...d5 hits e4
        self.assertEqual(f["pawn_break_rate"], 1.0)


class Endgame(unittest.TestCase):
    FEN = "r3k3/ppp1q3/8/8/8/8/PPP1Q3/R3K3 w - - 0 1"
    MOVES = "1. Qxe7+ Kxe7 2. Kd2 Kd6"

    def test_reaches_rook_endgame_after_queen_trade(self):
        w, rows = side(self.MOVES, W, fen=self.FEN)
        self.assertEqual([r["phase"] for r in rows], ["opening", "endgame"])
        self.assertEqual(w["reached_endgame"], 1)
        self.assertEqual(w["endgame_start_frac"], 1.0)  # starts at white's move 2 of 2
        self.assertEqual((w["eg_rook"], w["eg_queenless"], w["eg_mixed"]), (1, 1, 0))
        self.assertEqual(w["queen_exchange_init"], 1)
        self.assertAlmostEqual(w["eg_king_centrality_avg"], rows[1]["king_centrality"])

    def test_pawn_ending_reached(self):
        # rook endgame -> rooks trade -> pure pawn ending
        f, _ = side("1. Rxd7 Kxd7 2. Kd2 Kd6", W, fen="4k3/p2r4/8/8/8/8/P2R4/4K3 w - - 0 1")
        self.assertEqual((f["eg_rook"], f["eg_pawn_ending"]), (1, 1))
        rook_only, _ = side(self.MOVES, W, fen=self.FEN)
        self.assertEqual(rook_only["eg_pawn_ending"], 0)

    def test_no_endgame(self):
        f, _ = side(KNOWN_MOVES, W)
        self.assertEqual(f["reached_endgame"], 0)
        self.assertIsNone(f["endgame_start_frac"])
        self.assertIsNone(f["eg_king_centrality_avg"])


if __name__ == "__main__":
    unittest.main()
