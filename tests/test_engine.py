from issy_osborne.core.engine import IssyOsborneEngine
from issy_osborne.core.params import Params


def test_engine_runs():
    params = Params(np_points=101, ntau=1)
    engine = IssyOsborneEngine(params)
    results = engine.run()
    assert results.dx.size > 0
    assert results.profiles.shape[1] == results.dx.size
