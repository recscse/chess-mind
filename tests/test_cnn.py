import numpy as np
import chess
from chess_mind.cnn import ConvValueNet,conv,conv_backward
from chess_mind.value import features,load_checkpoint,train
from chess_mind.dataset import Config,write_jsonl

def test_conv_gradient():
    rng=np.random.default_rng(3)
    x=rng.normal(size=(2,3,8,8)); w=rng.normal(size=(4,3,3,3)); b=np.zeros(4)
    g=rng.normal(size=(2,4,8,8))
    gx,gw,gb=conv_backward(x,w,g)
    eps=1e-6
    for a,grad,idx in [(x,gx,(0,1,3,4)),(w,gw,(2,1,0,2)),(b,gb,(1,))]:
        old=a[idx]; a[idx]=old+eps; hi=np.sum(conv(x,w,b)*g)
        a[idx]=old-eps; lo=np.sum(conv(x,w,b)*g); a[idx]=old
        assert np.isclose((hi-lo)/(2*eps),grad[idx],rtol=1e-5,atol=1e-6)

def test_full_gradient_and_checkpoint(tmp_path):
    rng=np.random.default_rng(5)
    m=ConvValueNet(3,4); x=rng.normal(size=(2,1156)); y=np.array([.5,-.2])
    grads=m.gradients(x,y); eps=1e-6
    for p,g in zip(m.parameters(),grads):
        idx=tuple(0 for _ in p.shape); old=p[idx]
        p[idx]=old+eps; hi=np.mean((m.forward(x)[1]-y)**2)
        p[idx]=old-eps; lo=np.mean((m.forward(x)[1]-y)**2); p[idx]=old
        assert np.isclose((hi-lo)/(2*eps),g[idx],rtol=2e-4,atol=1e-7)
    before=np.mean((m.forward(x)[1]-y)**2)
    for _ in range(10): m.fit_epoch(x,y,.01)
    assert np.mean((m.forward(x)[1]-y)**2)<before
    path=tmp_path/"m.npz"; m.save(path,{"architecture":"cnn","feature_version":1,"hidden":3})
    loaded,_=load_checkpoint(path)
    np.testing.assert_array_equal(m.forward(x)[1],loaded.forward(x)[1])
    assert isinstance(loaded.evaluate_cp(chess.Board()),int)

def test_shared_training(tmp_path):
    data=tmp_path/"data.jsonl"; write_jsonl(data,Config(seed=42,games=10,max_plies=3,label_depth=1))
    for arch in ("dense","cnn"):
        path=tmp_path/(arch+".npz")
        report=train(data,path,epochs=2,hidden=3,seed=2,architecture=arch)
        assert report["architecture"]==arch
        assert load_checkpoint(path)[1]==report
