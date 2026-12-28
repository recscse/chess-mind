import pytest
torch=pytest.importorskip("torch")
import chess
from chess_mind.transformer_reply import child_rows, loss_fn, evaluate
from chess_mind.transformer_data import position_hash
from chess_mind.transformer_model import ChessTransformer, Config

class Teacher:
    def analyse(self, board, limit, root_moves):
        move=root_moves[0]
        return {"score":chess.engine.PovScore(chess.engine.Cp(10 if move==sorted(board.legal_moves,key=lambda m:m.uci())[0] else 0),board.turn)}

def test_generate_every_root_action_and_reply():
    board=chess.Board()
    rows=child_rows([{"fen":board.fen(),"position_hash":position_hash(board)}],Teacher(),10)
    assert len(rows)==20
    assert all(len(r["scores"])==20 for r in rows)
    assert len({r["position_hash"] for r in rows})==20

def test_masked_loss_gradient():
    x=torch.tensor([[1.,2.,float("-inf")]],requires_grad=True)
    s=torch.tensor([[0.,100.,0.]])
    m=torch.tensor([[True,True,False]])
    loss=loss_fn(x,s,m)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(x.grad).all()
    assert x.grad[0,2]==0

def test_response_metrics():
    board=chess.Board()
    rows=child_rows([{"fen":board.fen(),"position_hash":position_hash(board)}],Teacher(),10)[:2]
    model=ChessTransformer(Config(d_model=16,n_heads=2,n_layers=1,ffn_dim=32,dropout=0))
    metrics=evaluate(model,model.policy,rows,batch_size=1)
    assert metrics["positions"]==2
    assert 0<=metrics["top1"]<=1
    assert 0<=metrics["top3"]<=1
