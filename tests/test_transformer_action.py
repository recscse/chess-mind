import chess
import pytest
torch=pytest.importorskip('torch')
from chess_mind.transformer_model import Config
from chess_mind.transformer_action import ActionTransformer,action_loss,utility
from chess_mind.transformer_train import collate
from chess_mind.transformer_data import canonical_fen,position_hash

def fixture():
    b=chess.Board();moves=list(b.legal_moves);m=moves[0].uci()
    row={'fen':canonical_fen(b),'position_hash':position_hash(b),'policy':[m],'wdl':[.4,.4,.2]}
    return collate([row])

def test_action_gradients_and_padding():
    model=ActionTransformer(Config(d_model=16,n_heads=2,n_layers=1,ffn_dim=32,dropout=0))
    b=fixture();target=torch.zeros(1,b[3].shape[1],3);target[0,0]=torch.tensor([.7,.2,.1])
    mask=torch.zeros_like(b[3]);mask[0,0]=True
    loss=action_loss(model,b,target,mask);loss.backward()
    assert torch.isfinite(loss)
    assert model.action_wdl[-1].weight.grad.abs().sum()>0
    assert utility(torch.tensor([[[3.,0.,-3.]]]),torch.tensor([True])).item()>0
    assert utility(torch.tensor([[[3.,0.,-3.]]]),torch.tensor([False])).item()<0

def test_reject_illegal_label():
    b=fixture();m=ActionTransformer(Config(d_model=16,n_heads=2,n_layers=1,ffn_dim=32))
    mask=torch.zeros_like(b[3]);mask[0,0]=True;b[3][0,0]=False
    with pytest.raises(ValueError):action_loss(m,b,torch.zeros(1,b[3].shape[1],3),mask)
