from ftlab.config import load_config


def test_config_hash_stable():
    a = load_config()
    b = load_config()
    assert a.config_hash() == b.config_hash()
    assert len(a.config_hash()) == 16


def test_config_seed_and_ranks():
    cfg = load_config()
    assert cfg.seed == 7
    assert cfg.training.ranks == [8, 16]
    assert cfg.model.max_seq_length == 512
    assert cfg.selection.harmful_weight == 2.0
