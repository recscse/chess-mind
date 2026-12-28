"""Transformer training/evaluation mechanics on test-only synthetic labels."""
import pytest
import chess
torch=pytest.importorskip('torch')
from chess_mind.transformer_model import ChessTransformer,Config
from chess_mind.transformer_train import collate,losses,evaluate
from chess_mind.transformer_arena import summary

def test_collate_soft_labels_and_training_step():
    torch.set_num_threads(1);torch.manual_seed(3)
    b=chess.Board()
    row={'fen':b.fen(),'policy':['e2e4'],'policy_soft':{'e2e4':.7,'d2d4':.3},'wdl':[.4,.3,.3]}
    batch=collate([row])
    model=ChessTransformer(Config(32,4,2,64,0))
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    loss,*_=losses(model,batch,soft_policy_weight=.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()
    result=evaluate(model,[batch],'cpu',[.4,.3,.3])
    assert result['prior_wdl_loss']>0 and 0<=result['ece_10']<=1

def test_arena_unfinished_excluded():
    pairs=[[{'result':'win'},{'result':None}],[{'result':'draw'},{'result':'loss'}]]
    r=summary(pairs,bootstrap=100)
    assert (r['wins'],r['draws'],r['losses'],r['unfinished'],r['completed'])==(1,1,1,1,3)
    assert r['score']==.5 and r['elo_relative']==0

@pytest.mark.parametrize('inverted',[False,True])
def test_queen_odds_sanity_detects_inverted_labels(monkeypatch,inverted):
    import chess_mind.transformer_eval as ev
    def fake(model,board):
        white_up=bool(board.pieces(chess.QUEEN,chess.WHITE))
        if inverted and board.turn==chess.BLACK:white_up=not white_up
        return [],None,torch.tensor([.9,.05,.05] if white_up else [.05,.05,.9])
    monkeypatch.setattr(ev,'predict',fake)
    assert ev.queen_odds_sanity(None)['passed'] is (not inverted)
