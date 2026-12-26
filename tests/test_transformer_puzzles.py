"""Test-only puzzle records; terminal solutions must not inflate raw policy accuracy."""
import csv
import pytest
chess=pytest.importorskip('chess')
torch=pytest.importorskip('torch')
from chess_mind.transformer_model import ChessTransformer,Config
from chess_mind.transformer_puzzles import puzzles

def test_terminal_solution_excluded(tmp_path):
    path=tmp_path/'unit_only_puzzles.csv'
    fen='7k/p7/5KQ1/8/8/8/8/8 b - - 0 1'
    b=chess.Board(fen);b.push_uci('a7a6');b.push_uci('g6g7')
    assert b.is_checkmate()
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['FEN','Moves','Rating'])
        writer.writeheader();writer.writerow({'FEN':fen,'Moves':'a7a6 g6g7','Rating':1200})
    result=puzzles(ChessTransformer(Config(32,4,2,64,0)),path)['1200-1399']
    assert result['total']==0 and result['terminal_steps_skipped']==1 and result['no_nonterminal_decision']==1
