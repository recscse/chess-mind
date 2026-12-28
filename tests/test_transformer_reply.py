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

def test_cli_generate_then_train(tmp_path,monkeypatch):
    """Run the exact workflow entry points; only the engine process is faked."""
    import json,sys
    from chess_mind import transformer_reply as reply
    from chess_mind.transformer_model import save_checkpoint
    class Engine(Teacher):
        id={"name":"fake"}
        def configure(self,options): pass
        def __enter__(self): return self
        def __exit__(self,*exc): pass
    monkeypatch.setattr(chess.engine.SimpleEngine,"popen_uci",lambda path:Engine())
    fens={"train":"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1","val":"4k3/3p4/8/8/8/8/8/4K3 b - - 0 1"}
    for name,fen in fens.items():
        board=chess.Board(fen)
        (tmp_path/(name+".jsonl")).write_text(json.dumps({"fen":fen,"position_hash":position_hash(board)})+"\n")
    parent=tmp_path/"parent.pt"
    save_checkpoint(parent,ChessTransformer(Config(d_model=16,n_heads=2,n_layers=1,ffn_dim=32,dropout=0)),{"dataset_sha256":"test-only","metrics":{}})
    def cli(*args):
        monkeypatch.setattr(sys,"argv",["reply",*map(str,args)]);reply.main()
    out=tmp_path/"out"
    cli("generate","--train-roots",tmp_path/"train.jsonl","--val-roots",tmp_path/"val.jsonl","--out",out,"--engine","fake","--nodes",10)
    cli("train","--train-path",out/"train.jsonl","--val-path",out/"validation.jsonl","--parent-path",parent,
        "--output",tmp_path/"best.pt","--report",tmp_path/"report.json","--epochs",1)
    assert len(json.loads((tmp_path/"report.json").read_text())["history"])==1
