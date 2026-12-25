from chess_mind.benchmark import EVAL, TRAIN, run

def test_smoke_benchmark_is_deterministic_and_disjoint():
    assert set(TRAIN).isdisjoint(EVAL)
    a = run(seed=3, epochs=0, depth=1)
    b = run(seed=3, epochs=0, depth=1)
    assert a == b
    assert a["final_agreement"]["total"] == len(EVAL)
    assert 0 <= a["final_agreement"]["fraction"] <= 1
    assert a["first_epoch_loss"] is None
