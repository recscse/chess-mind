import chess
import pytest
from chess_mind.web import dispatch, position

def test_live_game_and_engine():
    s = dispatch({"action":"state"})
    assert len(s["legal"]) == 20
    s = dispatch({"action":"move","move":"e2e4"})
    assert s["turn"] == "black"
    s = dispatch({"action":"engine","moves":s["history"],"depth":1})
    assert len(s["history"]) == 2
    assert s["engine"]["nodes"] > 0
    assert position(s["history"]).fen() == s["fen"]

def test_invalid_and_terminal():
    with pytest.raises(ValueError):
        dispatch({"action":"move","move":"e2e5"})
    with pytest.raises(ValueError):
        dispatch({"action":"engine","depth":4})
    s = dispatch({"action":"engine","moves":["f2f3","e7e5","g2g4","d8h4"]})
    assert s["status"] == "CHECKMATE"
    assert s["winner"] == "black"
    assert s["engine"]["move"] is None
