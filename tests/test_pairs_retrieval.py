import numpy as np

from ziggurat_sfm import features, pipeline


def test_without_gps_each_image_gets_retrieval_neighbours_from_the_config(monkeypatch):
    n = 60
    rng = np.random.default_rng(0)
    desc = rng.normal(size=(n, 16))
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    monkeypatch.setattr(features, "thumbnail_descriptors", lambda path: np.zeros(1))
    monkeypatch.setattr(pipeline.pairing, "vlad_descriptors", lambda d: desc)
    names = [f"{i}.jpg" for i in range(n)]
    few = pipeline.choose_pairs(names, {}, pipeline.Config(exhaustive_below=0, retrieval_neighbors=5), "d")
    many = pipeline.choose_pairs(names, {}, pipeline.Config(exhaustive_below=0, retrieval_neighbors=30), "d")
    assert len(many) > 2 * len(few) / 1.5
    assert all(sum(i in p for p in many) >= 30 for i in range(n))
    assert pipeline.Config().retrieval_neighbors == 32


def test_the_automatic_global_attempt_retriangulates_and_the_incremental_one_does_not():
    cfg = pipeline.Config()
    assert pipeline._first_attempt(cfg, "global").retriangulate is True
    assert pipeline._first_attempt(cfg, "global").mapper == "global"
    assert pipeline._first_attempt(cfg, "incremental").retriangulate is False
    assert pipeline._first_attempt(pipeline.Config(retriangulate=True), "incremental").retriangulate is True
