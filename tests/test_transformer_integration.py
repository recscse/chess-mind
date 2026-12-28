"""Integration tests for raw Transformer web and UCI adapters."""
import sys
import pytest
import chess
import chess.engine
torch=pytest.importorskip('torch')
from chess_mind.transformer_model import ChessTransformer,Config,save_checkpoint
from chess_mind import web
from chess_mind.transformer_agent import TransformerPolicy

@pytest.fixture
def checkpoint(tmp_path):
    torch.set_num_threads(1);torch.manual_seed(11)
    path=tmp_path/'unit-only.pt'
    save_checkpoint(path,ChessTransformer(Config(32,4,2,64,0)),{'dataset_sha256':'unit-only','metrics':{}})
    return path

def test_web_raw_transformer(checkpoint):
    web.configure_engine(str(checkpoint))
    try:
        state=web.dispatch({'action':'engine','moves':['e2e4'],'depth':3})
        result=state['engine']
        before=chess.Board();before.push_uci('e2e4')
        assert result['move'] in {m.uci() for m in before.legal_moves}
        assert result['score'] is None and len(result['wdl'])==3 and abs(sum(result['wdl'])-1)<1e-5
        assert '0-ply' in state['evaluator']
    finally:web.configure_engine(None)

def test_uci_raw_transformer(checkpoint):
    engine=chess.engine.SimpleEngine.popen_uci([sys.executable,'-m','chess_mind.uci','--checkpoint',str(checkpoint)],timeout=60)
    try:
        b=chess.Board()
        result=engine.play(b,chess.engine.Limit(time=.5))
        assert result.move in b.legal_moves
    finally:engine.quit()


def test_transformer_search_mode_is_explicit(checkpoint):
    b=chess.Board();agent=TransformerPolicy(checkpoint,mode='search')
    result=agent.choose(b,depth=1)
    assert result.move in b.legal_moves and isinstance(result.score,int)
    assert result.nodes>0 and len(result.wdl)==3

def test_play_inputs_match_training_inputs(tmp_path,monkeypatch):
    """Lichess rows have no clocks or history, so play must not claim to know them."""
    import chess_mind.transformer_future as future
    from chess_mind.transformer_agent import TransformerPolicy
    from chess_mind.transformer_model import ChessTransformer,Config,save_checkpoint
    from chess_mind.transformer_train import collate
    model=ChessTransformer(Config(16,2,1,32,0));path=tmp_path/'t.pt'
    save_checkpoint(path,model,{'dataset_sha256':'test-only','metrics':{}})
    b=chess.Board()
    for u in 'e2e4 e7e5 g1f3 b8c6'.split():b.push_uci(u)
    expected=collate([{'fen':b.fen(),'policy':['f1b5'],'wdl':[1.,0.,0.]}])[1][0]
    seen=[];original=ChessTransformer.encode_steps
    monkeypatch.setattr(ChessTransformer,'encode_steps',lambda self,sq,md,loops=None:(seen.append(md.clone()),original(self,sq,md,loops))[1])
    agent=TransformerPolicy(path);agent.choose(b);agent.evaluate_cp(b);future.value_white(agent.model,[b])
    assert len(seen)==3 and all(torch.equal(m[0],expected) for m in seen)
