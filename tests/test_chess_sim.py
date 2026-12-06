import unittest

import numpy as np

from desktop_arm import chess_sim, paraflex


class ChessGeometryTests(unittest.TestCase):
    def test_start_position_has_32_pieces(self):
        board = chess_sim.parse_fen(chess_sim.START_FEN)
        self.assertEqual(len(board), 32)
        self.assertEqual(board["e1"], "K")
        self.assertEqual(board["d8"], "q")

    def test_bad_fen_rejected(self):
        with self.assertRaises(ValueError):
            chess_sim.parse_fen("8/8/8")

    def test_square_layout(self):
        np.testing.assert_allclose(chess_sim.square_center("a1")[1], 3.5 * chess_sim.SQUARE)
        self.assertLess(chess_sim.square_center("e1")[0], chess_sim.square_center("e8")[0])

    def test_pieces_fit_squares(self):
        for shape in chess_sim.SHAPES.values():
            radius_scale, _ = shape.size
            self.assertLess(2 * shape.profile[0][0] * radius_scale, chess_sim.SQUARE)

    def test_grip_opening_within_paraflex_stroke(self):
        for letter in chess_sim.SHAPES:
            self.assertLess(chess_sim.grip_open(letter), paraflex.SERVO_MAX)


@unittest.skipUnless(paraflex.MODEL.exists(), "ParaFlex MJCF not fetched")
class ChessMoveTests(unittest.TestCase):
    def test_white_pawn_double_step(self):
        self.assertTrue(chess_sim.run_move("e2e4").success)

    def test_black_knight_far_rank(self):
        self.assertTrue(chess_sim.run_move("g8f6").success)

    def test_king_near_rank_leaned_grasp(self):
        fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        self.assertTrue(chess_sim.run_move("e1e2", fen).success)

    def test_capture_rejected(self):
        with self.assertRaises(ValueError):
            chess_sim.run_move("e1e2")


if __name__ == "__main__":
    unittest.main()
