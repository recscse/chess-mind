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

@pytest.mark.parametrize("architecture", ["dense", "cnn"])
def test_checkpoint_game_both_colors(tmp_path, monkeypatch, architecture):
    from chess_mind import web
    from chess_mind.value import ValueNet, FEATURE_VERSION
    from chess_mind.cnn import ConvValueNet
    monkeypatch.setattr(web, "ENGINE_EVALUATOR", web.ENGINE_EVALUATOR)
    monkeypatch.setattr(web, "ENGINE_NAME", web.ENGINE_NAME)
    model = ValueNet(4, 7) if architecture == "dense" else ConvValueNet(4, 7)
    path = tmp_path / "model.npz"
    model.save(path, {"architecture": architecture, "hidden": 4,
                      "feature_version": FEATURE_VERSION})
    web.configure_engine(str(path))
    # Human White: e4, engine replies as Black.
    s = web.dispatch({"action": "move", "move": "e2e4"})
    s = web.dispatch({"action": "engine", "moves": s["history"], "depth": 1})
    assert len(s["history"]) == 2
    assert s["engine"]["move"] == s["history"][-1]
    assert s["engine"]["evaluator"] == architecture + " neural"
    assert position(s["history"]).fen() == s["fen"]
    # Human Black: engine moves first, then human chooses a legal reply.
    s = web.dispatch({"action": "engine", "depth": 1})
    assert len(s["history"]) == 1
    reply = s["legal"][0]
    s = web.dispatch({"action": "move", "moves": s["history"], "move": reply})
    assert len(s["history"]) == 2
    assert s["turn"] == "white"
    web.configure_engine()
    assert web.dispatch({"action": "state"})["evaluator"] == "classical"

def test_state_supports_review_and_ends_on_threefold():
    moves = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    s = dispatch({"action": "state", "moves": moves})
    assert s["san"][:2] == ["Nf3", "Nf6"] and len(s["fens"]) == len(s["checks"]) == 9
    assert s["fens"][-1] == s["fen"] and s["status"] == "THREEFOLD_REPETITION" and s["winner"] is None
    assert dispatch({"action": "state", "moves": moves[:4]})["status"] == "playing"
    assert dispatch({"action": "state", "moves": ["e2e4", "f7f6", "d1h5"]})["checks"][-1]

def test_bad_checkpoint_rejected(tmp_path):
    from chess_mind import web
    path = tmp_path / "bad.npz"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError):
        web.configure_engine(str(path))

def test_http_play_with_cnn(tmp_path, monkeypatch):
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import urlopen, Request
    from chess_mind import web
    from chess_mind.cnn import ConvValueNet
    from chess_mind.value import FEATURE_VERSION
    monkeypatch.setattr(web, "ENGINE_EVALUATOR", web.ENGINE_EVALUATOR)
    monkeypatch.setattr(web, "ENGINE_NAME", web.ENGINE_NAME)
    path = tmp_path / "cnn.npz"
    ConvValueNet(4, 1).save(path, {"architecture": "cnn", "hidden": 4,
                                  "feature_version": FEATURE_VERSION})
    web.configure_engine(str(path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % server.server_port
    def post(data):
        req = Request(base + "/api", data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=10) as response:
            return json.load(response)
    try:
        with urlopen(base, timeout=10) as response:
            page = response.read().decode()
            assert 'id="board"' in page and 'game.evaluator' in page
        with urlopen(base + "/piece/N.svg", timeout=10) as response:
            assert response.headers["Content-Type"] == "image/svg+xml" and b"<svg" in response.read()
        s = post({"action": "engine", "depth": 1})
        assert s["evaluator"] == "cnn neural"
        assert len(s["history"]) == 1
        s = post({"action": "move", "moves": s["history"], "move": s["legal"][0]})
        assert len(s["history"]) == 2
        assert position(s["history"]).fen() == s["fen"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
