"""Exact rules adapter; python-chess owns legal state transitions."""
import chess
import numpy as np

class Game:
    def __init__(self, board=None):
        self.board = chess.Board() if board is None else board.copy(stack=True)

    def legal_moves(self):
        return tuple(self.board.legal_moves)

    def push(self, uci):
        move = chess.Move.from_uci(uci)
        if move not in self.board.legal_moves:
            raise ValueError(f"Illegal move: {uci}")
        self.board.push(move)

    def outcome(self, claim_draw=False):
        return self.board.outcome(claim_draw=claim_draw)

    def encode(self):
        """12 piece planes + turn, 4 castling rights, en-passant target.
        Row 0 = rank 1, column 0 = file a. Clocks/history are separate.
        """
        b = self.board
        x = np.zeros((18, 8, 8), dtype=np.float32)
        for sq, p in b.piece_map().items():
            plane = (0 if p.color == chess.WHITE else 6) + p.piece_type - 1
            x[plane, chess.square_rank(sq), chess.square_file(sq)] = 1
        for i, flag in enumerate((b.turn == chess.WHITE,
            b.has_kingside_castling_rights(chess.WHITE), b.has_queenside_castling_rights(chess.WHITE),
            b.has_kingside_castling_rights(chess.BLACK), b.has_queenside_castling_rights(chess.BLACK)), 12):
            x[i].fill(flag)
        if b.ep_square is not None:
            x[17, chess.square_rank(b.ep_square), chess.square_file(b.ep_square)] = 1
        return x, {"halfmove_clock": b.halfmove_clock, "fullmove_number": b.fullmove_number,
                   "move_history_uci": tuple(m.uci() for m in b.move_stack), "fen": b.fen()}
