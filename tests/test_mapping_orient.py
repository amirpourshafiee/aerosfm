"""Models without GPS must come out the right way up (cameras looking down, -z)."""
import numpy as np
import pytest

from ziggurat_sfm import mapping


class _Rot:
    def __init__(self, R):
        self.R = np.asarray(R, float)

    def matrix(self):
        return self.R


class _Pose:
    def __init__(self, R):
        self.rotation = _Rot(R)


class _Image:
    has_pose = True

    def __init__(self, view_dir):
        z = np.asarray(view_dir, float)
        z /= np.linalg.norm(z)
        x = np.cross([0.0, 1.0, 0.0], z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
        self.R = np.stack([x, np.cross(z, x), z])          # cam_from_world rotation

    def cam_from_world(self):
        return _Pose(self.R)


class _Rec:
    def __init__(self, dirs):
        self.images = {i: _Image(d) for i, d in enumerate(dirs)}
        self.sim = None

    def transform(self, sim):
        self.sim = sim

    def mean_dir_after(self):
        Rs = np.asarray(self.sim.rotation.matrix()) if self.sim is not None else np.eye(3)
        return Rs @ np.mean([im.R.T @ [0, 0, 1] for im in self.images.values()], axis=0)


@pytest.mark.parametrize("dirs", [[(0, 0, 1)] * 3, [(0.1, 0, 1), (0, 0.1, 1), (-0.1, 0, 1)], [(1, 0, 1)] * 2])
def test_model_looking_up_the_z_axis_is_turned_to_look_down(dirs):
    rec = _Rec(dirs)
    angle = mapping.orient_up(rec)
    assert angle > 40
    m = rec.mean_dir_after()
    m /= np.linalg.norm(m)
    assert np.allclose(m, [0, 0, -1], atol=1e-6)


def test_model_already_looking_down_is_left_alone():
    rec = _Rec([(0, 0, -1)] * 3)
    assert mapping.orient_up(rec) == 0.0 and rec.sim is None


def test_rotation_is_proper_and_keeps_scale():
    rec = _Rec([(0, 0, 1)] * 2)
    mapping.orient_up(rec)
    Rs = np.asarray(rec.sim.rotation.matrix())
    assert np.allclose(Rs @ Rs.T, np.eye(3)) and np.isclose(np.linalg.det(Rs), 1.0)
    assert np.isclose(rec.sim.scale, 1.0)
