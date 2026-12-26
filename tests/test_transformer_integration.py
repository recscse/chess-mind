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
    engine=chess.engine.SimpleEngine.popen_uci([sys.executable,'-m','chess_mind.uci','--checkpoint',str(checkpoint)])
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
