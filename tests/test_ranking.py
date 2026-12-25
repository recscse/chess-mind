import chess
import numpy as np
from chess_mind.ranking import candidate_group,pairs,rank_loss,fit
from chess_mind.value import ValueNet

def test_group_perspective_and_restoration():
    for fen in ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1","4k3/8/8/8/8/8/p7/4K3 b - - 0 1"):
        b=chess.Board(fen); before=b.fen()
        x,y=candidate_group(b)
        moves=sorted(b.legal_moves,key=lambda m:m.uci())
        promotion=next(i for i,m in enumerate(moves) if m.promotion==chess.QUEEN)
        assert y[promotion]>y.min()
        assert b.fen()==before

def test_pairs_exclude_ties_and_gradient():
    assert len(pairs(np.array([1.,1.,0.]))[0])==2
    b=chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    g=[candidate_group(b)]
    m=ValueNet(4,1)
    loss,grads=rank_loss(m,g,True)
    eps=1e-5; old=m.v[0]
    m.v[0]=old+eps; plus=rank_loss(m,g)
    m.v[0]=old-eps; minus=rank_loss(m,g)
    m.v[0]=old
    assert np.isclose((plus-minus)/(2*eps),grads[2][0],rtol=1e-4)
    for _ in range(50):
        fit(m,g[0][0],np.zeros(len(g[0][0])),g,"ranking",lr=.1)
    assert rank_loss(m,g)<loss
