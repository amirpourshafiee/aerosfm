import inspect

from benchmarks import run_benchmark
from ziggurat_sfm import features


def test_learned_only_ablations_select_one_detector():
    assert run_benchmark.ABLATIONS["superpoint_only"]["detectors"] == ("superpoint",)
    assert run_benchmark.ABLATIONS["aliked_only"]["detectors"] == ("aliked",)
    assert run_benchmark.ABLATIONS["superpoint_plus_sift"]["detectors"] == ("sift", "superpoint")


def test_learned_class_accepts_both_kinds_and_caches_apart():
    assert "kind" in inspect.signature(features.Learned.__init__).parameters
    src = inspect.getsource(features.build_database)
    assert 'f"{kind}_{max_image_size}_{n}.pt"' in src
    assert "lg_{kind}_" in src


def test_binary_features_match_a_shifted_copy_with_the_right_offset(tmp_path):
    import cv2
    import numpy as np

    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (480, 640), dtype=np.uint8), (0, 0), 2)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
    shifted = np.roll(base, (0, 20), axis=(0, 1))
    cv2.imwrite(str(tmp_path / "a.png"), base)
    cv2.imwrite(str(tmp_path / "b.png"), shifted)
    for kind in ("orb", "akaze", "kaze"):
        det = features.BinaryFeatures(kind, max_keypoints=2000)
        a, b = det.extract(tmp_path / "a.png"), det.extract(tmp_path / "b.png")
        m = det.match(a, b)
        assert len(m) > 20, kind
        dx = b["keypoints"][m[:, 1], 0] - a["keypoints"][m[:, 0], 0]
        assert abs(np.median(dx) - 20) < 1.0, kind


def test_orb_and_akaze_ablations_and_unknown_kind():
    import pytest

    assert run_benchmark.ABLATIONS["orb_only"]["detectors"] == ("orb",)
    assert run_benchmark.ABLATIONS["akaze_only"]["detectors"] == ("akaze",)
    with pytest.raises(ValueError):
        features.BinaryFeatures("nope")


def test_kaze_ablation_uses_float_descriptors(tmp_path):
    import cv2
    import numpy as np

    assert run_benchmark.ABLATIONS["kaze_only"]["detectors"] == ("kaze",)
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 255, (300, 400), dtype=np.uint8), (0, 0), 2)
    cv2.imwrite(str(tmp_path / "a.png"), cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX))
    out = features.BinaryFeatures("kaze").extract(tmp_path / "a.png")
    assert out["descriptors"].dtype == np.float32 and out["descriptors"].shape[1] == 64
