import json
import pytest
import chess

torch = pytest.importorskip("torch")
from chess_mind.transformer_data import canonical_fen, position_hash, split_for, encode_state, legal_actions, validate_splits, prepare
from chess_mind.transformer_model import ChessTransformer, Config, predict, save_checkpoint, load_checkpoint

def test_state_and_legal_moves():
    b=chess.Board()
    squares,meta=encode_state(b)
    assert len(squares)==64 and squares[0]==4 and squares[4]==6 and squares[63]==10
    assert len(meta)==12 and meta[9:]==[0,0,0]
    _,known=encode_state(b,history_available=False,clocks_known=True)
    assert known[9:]==[1,1,0] and known[8]>0
    assert len(legal_actions(b)[0])==20
    for fen,expected in [
        ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',{'e1g1','e1c1'}),
        ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',{'e5d6'}),
        ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1',{'a7a8q','a7a8r','a7a8b','a7a8n'})]:
        moves,actions=legal_actions(chess.Board(fen))
        assert expected <= {m.uci() for m in moves}
        assert len(set(actions))==len(moves)

def test_mask_and_sampling():
    torch.manual_seed(42)
    model=ChessTransformer(Config(32,4,2,64,0))
    b=chess.Board(); moves,actions=legal_actions(b); sq,meta=encode_state(b)
    a=torch.tensor([actions+[(0,0,0)]*5]); mask=torch.tensor([[True]*len(moves)+[False]*5])
    logits,wdl=model(torch.tensor([sq]),torch.tensor([meta]),a,mask)
    probs=logits.softmax(-1)
    assert logits.shape==(1,25) and wdl.shape==(1,3)
    assert torch.isneginf(logits[0,20:]).all() and (probs[0,20:]==0).all()
    for i in torch.multinomial(probs[0],1000,replacement=True):
        assert moves[i] in b.legal_moves
    with pytest.raises(ValueError): model(torch.tensor([sq]),torch.tensor([meta]),a,torch.zeros_like(mask))

def test_split_leakage():
    b=chess.Board(); c=b.copy(); c.halfmove_clock=30
    assert canonical_fen(b)==canonical_fen(c) and position_hash(b)==position_hash(c)
    assert split_for(position_hash(b))==split_for(position_hash(c))
    with pytest.raises(ValueError,match='leakage'):
        validate_splits({'train':[{'fen':b.fen()}],'test':[{'fen':c.fen()}]})

def test_checkpoint_and_overfit(tmp_path):
    torch.set_num_threads(1); torch.manual_seed(7)
    model=ChessTransformer(Config(32,4,2,64,0))
    b=chess.Board(); moves,actions=legal_actions(b); sq,meta=encode_state(b)
    inputs=(torch.tensor([sq]),torch.tensor([meta]),torch.tensor([actions]),torch.ones((1,len(moves)),dtype=torch.bool))
    opt=torch.optim.AdamW(model.parameters(),lr=.005)
    target=torch.tensor([0]); wdl_target=torch.tensor([0])
    def loss():
        p,v=model(*inputs)
        return torch.nn.functional.cross_entropy(p,target)+torch.nn.functional.cross_entropy(v,wdl_target)
    initial=loss().item()
    for _ in range(80):
        opt.zero_grad(); l=loss(); l.backward(); opt.step()
    assert loss().item()<initial*.1
    path=tmp_path/'tiny.pt'; save_checkpoint(path,model,{'dataset_sha256':'test-only','metrics':{'loss':loss().item()}})
    loaded,meta=load_checkpoint(path)
    assert meta['dataset_sha256']=='test-only'
    assert torch.allclose(model(*inputs)[0],loaded(*inputs)[0],atol=1e-6)
    moves,policy,wdl=predict(loaded,b)
    assert moves[int(policy.argmax())] in b.legal_moves and torch.isclose(wdl.sum(),torch.tensor(1.))

def test_missing_real_data_fails(tmp_path):
    with pytest.raises(ValueError,match='Lichess'):
        prepare(None,tmp_path)
