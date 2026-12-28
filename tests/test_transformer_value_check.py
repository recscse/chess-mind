"""Value-check mechanics; a material engine stands in for Stockfish."""
import json
import sys
import pytest
torch = pytest.importorskip("torch")
import chess
import chess.engine
from chess_mind import transformer_value_check as check
from chess_mind.transformer_data import score_wdl
from chess_mind.transformer_model import ChessTransformer, Config, save_checkpoint


def score(board):
    cp = 100 * sum(v * (len(board.pieces(p, True)) - len(board.pieces(p, False))) for p, v in check.POINTS.items())
    return chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE)


class Engine:
    def __enter__(self): return self
    def __exit__(self, *exc): pass
    def configure(self, options): pass
    def analyse(self, board, limit): return {"score": score(board)}


@pytest.mark.parametrize("inverted", [False, True])
def test_cli_accepts_correct_and_rejects_inverted_black_labels(tmp_path, monkeypatch, inverted):
    rows = []
    for square in (chess.A2, chess.B1, chess.A1, chess.D1, chess.A7, chess.B8, chess.A8, chess.D8):
        for turn in chess.COLORS:
            board = chess.Board()
            board.remove_piece_at(square)
            board.turn = turn
            wdl = score_wdl(score(board))
            rows.append({"fen": board.fen(), "wdl": wdl[::-1] if inverted and not turn else wdl})
    for split in ("train", "test"):
        (tmp_path / f"{split}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    path = tmp_path / "m.pt"
    save_checkpoint(path, ChessTransformer(Config(16, 2, 1, 32, 0)), {"dataset_sha256": "test-only", "metrics": {}})
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: Engine())
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["check", "model", "--data", str(tmp_path), "--engine", "fake",
                                      "--checkpoint", str(path), "--output", str(out)])
    if inverted:
        with pytest.raises(SystemExit, match="point of view"):
            check.main()
    else:
        check.main()
    result = json.loads(out.read_text())
    assert result["label_correlation"]["white_to_move"] > .99
    assert (result["label_correlation"]["black_to_move"] < -.99) is inverted
    if not inverted:
        assert result["piece_counting"]["all"]["wrong_winner_when_decisive"] == 0
        assert not result["transformer_minus_piece_counting"]["transformer_better"]
