import pytest
torch = pytest.importorskip('torch')
from chess_mind.transformer_model import ChessTransformer,Config,save_checkpoint
from chess_mind.transformer_action_q import ActionQTransformer,q_loss,load_q,KIND
from chess_mind.transformer_action_v3 import atomic_save

def test_q_mask_bounds_and_gradients():
    model=ActionQTransformer(Config(d_model=16,n_heads=4,n_layers=1,ffn_dim=32,dropout=0))
    sq=torch.zeros(2,64,dtype=torch.long)
    md=torch.zeros(2,12)
    a=torch.tensor([[[0,1,0],[1,2,0],[0,0,0]],[[0,1,0],[1,2,0],[2,3,0]]])
    m=torch.tensor([[True,True,False],[True,True,True]])
    q=model.q_values(sq,md,a,m)
    assert q.shape==(2,3)
    assert q[0,2]==0
    assert (q[m].abs()<=1).all()
    scores=torch.tensor([[100.,-100.,0.],[50.,0.,-50.]])
    loss,reg,rank=q_loss(q,scores,m)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.action_q[-1].weight.grad.abs().sum()>0

def test_q_loss_order_and_padding():
    m=torch.tensor([[True,True,False]])
    scores=torch.tensor([[100.,-100.,99999.]])
    good=torch.tensor([[.8,-.8,0.]])
    bad=torch.tensor([[-.8,.8,0.]])
    assert q_loss(good,scores,m)[0]<q_loss(bad,scores,m)[0]
    assert q_loss(good,scores,m)[0]==q_loss(torch.tensor([[.8,-.8,999.]]),scores,m)[0]

def test_ties_have_no_pairwise_gradient():
    p=torch.tensor([[.1,.2]],requires_grad=True)
    m=torch.tensor([[True,True]])
    _,_,rank=q_loss(p,torch.tensor([[10.,10.]]),m)
    assert rank.item()==0
    rank.backward()
    assert torch.equal(p.grad,torch.zeros_like(p))

def test_parent_and_checkpoint_roundtrip(tmp_path):
    cfg=Config(d_model=16,n_heads=4,n_layers=1,ffn_dim=32,dropout=0)
    parent=ChessTransformer(cfg)
    p=tmp_path/"parent.pt"
    save_checkpoint(p,parent,{"dataset_sha256":"x","metrics":{}})
    q=ActionQTransformer.from_parent(p)
    for key,value in parent.state_dict().items():
        assert torch.equal(value,q.state_dict()[key])
    target=tmp_path/"q.pt"
    atomic_save(target,{"kind":KIND,"encoding_version":1,"config":cfg.__dict__,"state_dict":q.state_dict()})
    restored,obj=load_q(target)
    assert obj["kind"]==KIND
    for key,value in q.state_dict().items():
        assert torch.equal(value,restored.state_dict()[key])

def test_invalid_mask_and_loss_rejected():
    model=ActionQTransformer(Config(d_model=16,n_heads=4,n_layers=1,ffn_dim=32))
    with pytest.raises(ValueError):
        model.q_values(torch.zeros(1,64,dtype=torch.long),torch.zeros(1,12),torch.zeros(1,1,3,dtype=torch.long),torch.tensor([[False]]))
    with pytest.raises(ValueError):
        q_loss(torch.tensor([[float("nan")]]),torch.tensor([[0.]]),torch.tensor([[True]]))
