import json
import chess
import pytest

torch = pytest.importorskip("torch")
from chess_mind.transformer_data import position_hash
from chess_mind.transformer_model import ChessTransformer, Config, save_checkpoint, load_checkpoint
from chess_mind.transformer_ranking import make_labels, load_labels, ranking_loss, collate, fit, metrics


def label(board, offset=0):
    return {"schema":1,"position_hash":position_hash(board),"fen":board.fen(),
            "moves":{m.uci():i+offset for i,m in enumerate(sorted(board.legal_moves,key=lambda m:m.uci()))},
            "nodes_per_root_move":10,"score_pov":"side_to_move","mate_score":100000}


def write(path, rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    return path


def test_complete_labels_and_black_pov(monkeypatch):
    b=chess.Board(); b.push_uci("e2e4")
    monkeypatch.setattr("chess_mind.transformer_ranking.stockfish_scores",
                        lambda engine,board,nodes:{m:10 for m in board.legal_moves})
    row={"fen":b.fen(),"position_hash":position_hash(b)}
    result=make_labels(row,None,10)
    assert result["score_pov"]=="side_to_move"
    assert set(result["moves"])=={m.uci() for m in b.legal_moves}
    assert b.turn==chess.BLACK
    row["position_hash"]="bad"
    with pytest.raises(ValueError,match="hash"):
        make_labels(row,None,10)


def test_incomplete_and_duplicate_labels_rejected(tmp_path):
    r=label(chess.Board()); r["moves"].pop(next(iter(r["moves"])))
    with pytest.raises(ValueError,match="incomplete"):
        load_labels(write(tmp_path/"bad.jsonl",[r]))
    r=label(chess.Board())
    with pytest.raises(ValueError,match="duplicate"):
        load_labels(write(tmp_path/"dup.jsonl",[r,r]))


def test_pairwise_and_listwise_prefer_correct_order_and_ignore_padding():
    scores=torch.tensor([[100.,0.,-100.,0.]])
    mask=torch.tensor([[True,True,True,False]])
    good=torch.tensor([[2.,0.,-2.,999.]],requires_grad=True)
    bad=torch.tensor([[-2.,0.,2.,-999.]])
    loss,pair,lst=ranking_loss(good,scores,mask)
    assert loss < ranking_loss(bad,scores,mask)[0]
    assert torch.isfinite(pair) and torch.isfinite(lst)
    # Pairwise gradients always push better moves upward. The combined listwise
    # objective can reduce an overconfident logit, so do not assume its sign.
    pair.backward(retain_graph=True)
    assert good.grad[0,3]==0
    assert good.grad[0,0]<0 and good.grad[0,2]>0
    good.grad.zero_()
    loss.backward()
    assert good.grad[0,3]==0 and torch.isfinite(good.grad).all()


def test_ties_single_move_and_mate_clipping():
    logits=torch.tensor([[1.,1.]])
    mask=torch.tensor([[True,True]])
    _,pair,_=ranking_loss(logits,torch.tensor([[100000.,100000.]]),mask)
    assert pair==0
    _,pair,_=ranking_loss(torch.tensor([[0.]]),torch.tensor([[100000.]]),torch.tensor([[True]]))
    assert pair==0
    assert torch.isfinite(ranking_loss(logits,torch.tensor([[100000.,-100000.]]),mask)[0])


def test_fit_checkpoint_and_overlap_guard(tmp_path):
    b=chess.Board(); b.push_uci("e2e4")
    tr=write(tmp_path/"tr.jsonl",[label(chess.Board())])
    va=write(tmp_path/"va.jsonl",[label(b)])
    model=ChessTransformer(Config(16,2,1,32,0.))
    parent=tmp_path/"parent.pt"
    save_checkpoint(parent,model,{"dataset_sha256":"fixture","metrics":{}})
    best=tmp_path/"best.pt"; report=tmp_path/"report.json"
    history=fit(tr,va,parent,best,report,epochs=2,batch_size=1)
    assert len(history)==2
    trained,meta=load_checkpoint(best)
    assert meta["ranking_signature"]["parent_sha256"]
    assert metrics(trained,load_labels(va))["positions"]==1
    with pytest.raises(ValueError,match="overlap"):
        fit(tr,tr,parent,tmp_path/"x.pt",tmp_path/"x.json",epochs=1)


def test_masked_collate_covers_all_moves():
    b=chess.Board()
    sq,md,a,mask,s=collate([label(b)])
    assert mask.sum().item()==b.legal_moves.count()
    assert a.shape[-1]==3 and sq.shape==(1,64)
