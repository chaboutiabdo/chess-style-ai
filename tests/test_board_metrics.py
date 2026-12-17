"""Chess-structure measurements on hand-built positions with known answers."""

import unittest

import chess

from chess_style_ai.features import board_metrics as bm

W, B = chess.WHITE, chess.BLACK


def board(fen):
    return chess.Board(fen)


class PawnStructure(unittest.TestCase):
    def test_isolated_doubled_islands_passed(self):
        # White pawns a2, c2, c3, e4, f2; no black pawns.
        s = bm.pawn_structure(board("4k3/8/8/8/4P3/2P5/P1P2P2/4K3 w - - 0 1"), W)
        self.assertEqual(s["isolated"], 3)  # a2, c2, c3
        self.assertEqual(s["doubled"], 1)  # c-file
        self.assertEqual(s["islands"], 3)  # {a} {c} {e,f}
        self.assertEqual(s["passed"], 5)  # no enemy pawns at all
        self.assertEqual(s["connected_passed"], 2)  # e4 + f2
        self.assertAlmostEqual(s["advancement"], 8 / 5)

    def test_backward_chain_passed(self):
        # White d3, e4; black c5. d3 is backward (no support, d4 hit by c5).
        b = board("4k3/8/8/2p5/4P3/3P4/8/4K3 w - - 0 1")
        s = bm.pawn_structure(b, W)
        self.assertEqual(s["backward"], 1)
        self.assertEqual(s["chain_links"], 1)  # e4 defended by d3
        self.assertEqual(s["passed"], 1)  # e4 (c5 is not on d/e/f)
        self.assertEqual(s["isolated"], 0)
        sb = bm.pawn_structure(b, B)
        self.assertEqual((sb["isolated"], sb["passed"]), (1, 0))

    def test_black_perspective_advancement(self):
        s = bm.pawn_structure(chess.Board(), B)
        self.assertEqual(s["advancement"], 1.0)
        self.assertEqual(s["islands"], 1)

    def test_no_pawns(self):
        s = bm.pawn_structure(board("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), W)
        self.assertIsNone(s["advancement"])
        self.assertEqual(s["islands"], 0)


class Center(unittest.TestCase):
    def test_states(self):
        self.assertEqual(bm.center_state(chess.Board()), "semi")
        self.assertEqual(bm.center_state(board("4k3/8/8/4p3/4P3/8/8/4K3 w - - 0 1")), "closed")
        self.assertEqual(bm.center_state(board("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1")), "open")

    def test_tension(self):
        self.assertEqual(bm.tension_pairs(board("4k3/8/8/4p3/3P4/8/8/4K3 w - - 0 1")), 1)
        self.assertEqual(bm.tension_pairs(board("4k3/8/8/1p6/P7/8/8/4K3 w - - 0 1")), 0)  # a/b files

    def test_center_pawns(self):
        self.assertEqual(bm.center_pawns(board("4k3/8/8/3pp3/3P4/8/8/4K3 w - - 0 1"), W), 1)
        self.assertEqual(bm.center_pawns(board("4k3/8/8/3pp3/3P4/8/8/4K3 w - - 0 1"), B), 2)

    def test_pawn_break(self):
        b = board("4k3/8/8/4p3/8/8/3P4/4K3 w - - 0 1")
        move = chess.Move.from_uci("d2d4")
        b.push(move)
        self.assertTrue(bm.is_pawn_break(b, move, W))


class Pieces(unittest.TestCase):
    def test_outpost(self):
        self.assertEqual(bm.knight_outposts(board("4k3/8/8/3N4/4P3/8/8/4K3 w - - 0 1"), W), 1)
        # black pawn on e6 can still kick the knight -> not an outpost
        self.assertEqual(bm.knight_outposts(board("4k3/8/4p3/3N4/4P3/8/8/4K3 w - - 0 1"), W), 0)
        # own half -> never an outpost
        self.assertEqual(bm.knight_outposts(board("4k3/8/8/8/3N4/4P3/8/4K3 w - - 0 1"), W), 0)

    def test_black_outpost(self):
        self.assertEqual(bm.knight_outposts(board("4k3/8/8/3p4/4n3/8/8/4K3 b - - 0 1"), B), 1)

    def test_material_and_bishop_pair(self):
        b = chess.Board()
        self.assertEqual(bm.material(b, W), 39)
        self.assertEqual(bm.non_pawn_material(b, W), 31)
        self.assertEqual(bm.material_balance(b, W), 0)
        self.assertTrue(bm.has_bishop_pair(b, W))
        # c1 and e3 are both dark squares -> two bishops but no pair
        self.assertFalse(bm.has_bishop_pair(board("4k3/8/8/8/8/4B3/8/2B1K3 w - - 0 1"), W))
        # c1 (dark) + f1 (light) -> pair
        self.assertTrue(bm.has_bishop_pair(board("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1"), W))

    def test_king_centrality(self):
        self.assertEqual(bm.king_centrality(chess.Board(), W), 0)
        self.assertEqual(bm.king_centrality(board("4k3/8/8/8/3K4/8/8/8 w - - 0 1"), W), 3)

    def test_bishop_mobility(self):
        self.assertEqual(bm.bishop_mobility(board("4k3/8/8/8/3B4/8/8/4K3 w - - 0 1"), W), 13)
        self.assertIsNone(bm.bishop_mobility(board("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), W))


class Phase(unittest.TestCase):
    def test_endgame_detection_and_type(self):
        self.assertFalse(bm.is_endgame(chess.Board()))
        self.assertEqual(bm.phase(chess.Board()), "opening")
        rook = board("4k3/8/8/8/8/8/8/R3K2r w - - 0 1")
        self.assertTrue(bm.is_endgame(rook))
        self.assertEqual(bm.endgame_type(rook), "rook")
        self.assertEqual(bm.endgame_type(board("4k3/p7/8/8/8/8/P7/4K3 w - - 0 1")), "pawn")
        self.assertEqual(bm.endgame_type(board("4k3/8/8/8/8/8/8/1N2K1b1 w - - 0 1")), "minor")
        self.assertEqual(bm.endgame_type(board("4k3/8/8/8/8/8/8/Q3K2r w - - 0 1")), "mixed")


class Captures(unittest.TestCase):
    def test_capture_options(self):
        # White: Ra1 can take a2 pawn (cheaper victim), e4 can take Nd5 (even-or-better).
        b = board("4k3/8/8/3n4/4P3/8/p7/R3K3 w - - 0 1")
        n_legal, n_cap, n_even, n_equal, can_re = bm.capture_options(b, recapture_square=chess.D5)
        self.assertEqual((n_cap, n_even, n_equal, can_re), (2, 1, 0, True))
        self.assertEqual(n_legal, b.legal_moves.count())
        self.assertFalse(bm.capture_options(b, recapture_square=chess.H8)[4])

    def test_equal_capture(self):
        b = board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")  # exd5: pawn for pawn
        self.assertEqual(bm.capture_options(b)[1:4], (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
