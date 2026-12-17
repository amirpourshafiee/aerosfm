import cv2
import numpy as np
import pytest

from ziggurat_sfm import synthetic

W, H = 640, 480
K = np.array([[560.0, 0, W / 2], [0, 560.0, H / 2], [0, 0, 1]])


@pytest.fixture(scope="session")
def scene(tmp_path_factory):
    """18 rendered survey images with exact poses, depth and noisy GPS."""
    root = tmp_path_factory.mktemp("scene")
    (root / "images").mkdir()
    faces = synthetic.make_scene(seed=0)
    rng = np.random.default_rng(7)
    names, poses, depths, priors = [], {}, {}, {}
    for i, (R, C) in enumerate(synthetic.lawnmower(rows=3, cols=6)):
        name = f"img_{i:03d}.png"
        image, depth = synthetic.render(faces, K, R, C, W, H)
        cv2.imwrite(str(root / "images" / name), image)
        names.append(name)
        poses[name] = (R, C)
        depths[name] = depth
        priors[name] = C + rng.normal(0, [0.5, 0.5, 1.0])
    return {"dir": root / "images", "names": names, "poses": poses,
            "depths": depths, "priors": priors, "K": K, "size": (W, H)}


@pytest.fixture(scope="session")
def reconstruction(scene, tmp_path_factory):
    from ziggurat_sfm import pipeline

    work = tmp_path_factory.mktemp("work")
    cfg = pipeline.Config(exhaustive_below=0, spatial_neighbors=5, sequential_window=3,
                          gps_sigma=(0.5, 1.0))
    rec, report = pipeline.reconstruct(scene["dir"], scene["names"], work,
                                       priors=scene["priors"], cfg=cfg)
    return rec, report, work
