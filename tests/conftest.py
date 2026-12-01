import pytest


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    from agentfail.config import load_config

    root = tmp_path_factory.mktemp("agentfail")
    return load_config(overrides={
        "paths": {"data": str(root / "data"), "results": str(root / "results")},
        "spark": {"master": "local[2]", "shuffle_partitions": 4, "driver_memory": "2g"},
        "features": {"frac_cuts": [0.3, 0.5, 1.0], "step_cuts": [5], "monitor_checkpoints": [5, 10]},
        "model": {"folds": 3, "algos": ["lr"], "monitor_algo": "lr", "fpr_grid": [0.1]},
        "policy": {"permutations": 16, "bootstrap": 50, "budgets_x_median": [1, 2], "step_caps": [10]},
        "analysis": {"cuts": [5, 10], "learning_fractions": [0.5, 1.0], "learning_algos": ["lr"],
                     "permutation_repeats": 1},
    })


@pytest.fixture(scope="session")
def spark(cfg):
    from agentfail.spark import get_spark

    session = get_spark("agentfail-tests", cfg=cfg)
    yield session
    session.stop()
