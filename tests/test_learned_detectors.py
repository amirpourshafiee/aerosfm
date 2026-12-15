import inspect

from benchmarks import run_benchmark
from aerosfm import features


def test_learned_only_ablations_select_one_detector():
    assert run_benchmark.ABLATIONS["superpoint_only"]["detectors"] == ("superpoint",)
    assert run_benchmark.ABLATIONS["aliked_only"]["detectors"] == ("aliked",)
    assert run_benchmark.ABLATIONS["superpoint_plus_sift"]["detectors"] == ("sift", "superpoint")


def test_learned_class_accepts_both_kinds_and_caches_apart():
    assert "kind" in inspect.signature(features.Learned.__init__).parameters
    src = inspect.getsource(features.build_database)
    assert 'f"{kind}_{max_image_size}_{n}.pt"' in src
    assert "lg_{kind}_" in src
